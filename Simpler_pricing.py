# app.py
import streamlit as st
import numpy as np
import pandas as pd
import altair as alt
from dataclasses import dataclass
from typing import Literal, Dict, Tuple
from graphviz import Digraph
from datetime import datetime, timedelta

# ===== Optional LLM client for local Ollama =====
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # handle gracefully if package missing

# ---------------------------------
# Page / App config
# ---------------------------------
st.set_page_config(
    page_title="PPREA - Personalized Pricing & Revenue Enhancement Agentic AI engine",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("🧩 PPREA - Personalized Pricing & Revenue Enhancement Agentic AI engine")
st.caption(
    "Agent 1: Segmentation (+ balance, tenure, deciles) • Baseline ER (history-driven BAU) • "
    "Personalized ER (history × deciles × sensitivity) • Simulated Post-Performance Offers (boostable, min-yes enforced) • "
    "Agent 2 (metrics & learned sensitivity) • Workflow & Lineage • LLM Q&A"
)

# ---------------------------------
# Types / Constants
# ---------------------------------
Product = Literal["SePP", "TEPP", "LOP", "BT"]
SEGMENTS = ["Gamer", "Opportunity", "Must Save"]
ALL_PRODUCTS: Tuple[Product, ...] = ("SePP", "TEPP", "LOP", "BT")

DEFAULT_TIERS: Dict[Product, Tuple[float, float, float]] = {
    "SePP": (5.99, 6.99, 7.99),
    "TEPP": (5.99, 6.99, 7.99),
    "LOP": (5.99, 6.99, 7.99),
    "BT": (2.99, 3.99, 4.99),
}

# ---------------------------------
# Agent 1: SegmentAgent (simulate 100 customers)
# ---------------------------------
@dataclass
class SegmentAgent:
    n_customers: int = 100
    seed: int = 7

    def simulate(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        ids = np.arange(1, self.n_customers + 1)

        spend = rng.lognormal(mean=8.0, sigma=0.5, size=self.n_customers)
        pay = spend * rng.normal(loc=0.18, scale=0.05, size=self.n_customers)
        pay = np.clip(pay, 0, None)

        bt = rng.binomial(1, 0.35, size=self.n_customers)
        instal = rng.binomial(1, 0.45, size=self.n_customers)

        balance = rng.uniform(5000, 15000, size=self.n_customers)
        tenure = rng.integers(6, 37, size=self.n_customers)

        # Deciles 1..10 per product
        decile_sepp = rng.integers(1, 11, size=self.n_customers)
        decile_tepp = rng.integers(1, 11, size=self.n_customers)
        decile_lop  = rng.integers(1, 11, size=self.n_customers)
        decile_bt   = rng.integers(1, 11, size=self.n_customers)

        df = pd.DataFrame({
            "id": ids,
            "spend_last6month": spend.round(2),
            "paymentlast6month": pay.round(2),
            "BT_taker": bt.astype(int),
            "Instal_taker": instal.astype(int),
            "balance": balance.round(2),
            "tenure": tenure.astype(int),
            "decile_SePP": decile_sepp.astype(int),
            "decile_TEPP": decile_tepp.astype(int),
            "decile_LOP": decile_lop.astype(int),
            "decile_BT": decile_bt.astype(int),
        })

        # Segmentation heuristic
        p75_spend = np.percentile(df["spend_last6month"], 75)
        p75_pay   = np.percentile(df["paymentlast6month"], 75)
        p40_spend = np.percentile(df["spend_last6month"], 40)
        p40_pay   = np.percentile(df["paymentlast6month"], 40)

        def tag(row):
            if (row.spend_last6month >= p75_spend and row.paymentlast6month >= p75_pay):
                return "Gamer"
            if ((row.spend_last6month >= p40_spend and row.paymentlast6month >= p40_pay)
                or row.BT_taker or row.Instal_taker):
                return "Opportunity"
            return "Must Save"

        df["segment"] = df.apply(tag, axis=1)
        return df

# ---------------------------------
# History simulation (last 4 years) + price archive
# ---------------------------------
def build_price_archive() -> pd.DataFrame:
    now_year = datetime.now().year
    rows = []
    year_adjustments = {
        now_year - 4: -0.5,
        now_year - 3: -0.2,
        now_year - 2:  0.0,
        now_year - 1:  0.2,
    }
    for year, adj in year_adjustments.items():
        for p in ALL_PRODUCTS:
            base = np.array(DEFAULT_TIERS[p])
            drift = base + adj
            rows.append({
                "price_plan_version": int(year),
                "product": p,
                "low_price": float(drift[0]),
                "mid_price": float(drift[1]),
                "high_price": float(drift[2]),
            })
    return pd.DataFrame(rows)

def simulate_history(customers: pd.DataFrame, price_archive: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    required_cols = {"price_plan_version", "product", "low_price", "mid_price", "high_price"}
    missing = required_cols - set(price_archive.columns)
    if missing:
        raise ValueError(f"price_archive missing columns: {missing}. Got: {list(price_archive.columns)}")

    price_archive = price_archive.copy()
    price_archive["price_plan_version"] = price_archive["price_plan_version"].astype(int)
    price_archive["product"] = price_archive["product"].astype(str)

    rng = np.random.default_rng(seed)
    start_window = datetime.now() - timedelta(days=365*4)
    end_window = datetime.now()

    records = []
    for _, row in customers.iterrows():
        cid = int(row["id"])
        n_hist = int(np.clip(rng.poisson(0.8), 0, 5))
        if n_hist == 0:
            continue

        deciles = {
            "SePP": int(row.get("decile_SePP", 5)),
            "TEPP": int(row.get("decile_TEPP", 5)),
            "LOP":  int(row.get("decile_LOP", 5)),
            "BT":   int(row.get("decile_BT", 5)),
        }
        w = np.array([deciles[p] for p in ("SePP", "TEPP", "LOP", "BT")], dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.ones(4) / 4

        for k in range(n_hist):
            product = str(np.random.default_rng().choice(("SePP", "TEPP", "LOP", "BT"), p=w))

            t = rng.random()
            offer_start = start_window + timedelta(seconds=t * (end_window - start_window).total_seconds())
            version = int(offer_start.year)

            tier = rng.choice(["Low", "Mid", "High"], p=[0.3, 0.5, 0.2])

            pa = price_archive[
                (price_archive["price_plan_version"] == version) &
                (price_archive["product"] == product)
            ]
            if pa.empty:
                pa = price_archive[price_archive["product"] == product] \
                        .sort_values("price_plan_version") \
                        .tail(1)
            row_pa = pa.iloc[0]
            monthly_price = {"Low": float(row_pa["low_price"]),
                             "Mid": float(row_pa["mid_price"]),
                             "High": float(row_pa["high_price"])}[tier]

            orig_tenure = int(rng.integers(3, 37))
            orig_balance = float(rng.uniform(3000, 20000))

            paid_off_month = int(np.clip(int(orig_tenure + rng.normal(0, 4)), 1, 48))
            payoff_status = "early" if paid_off_month < orig_tenure else ("on_time" if paid_off_month == orig_tenure else "late")
            months_active = min(paid_off_month, orig_tenure)
            realized_revenue = (monthly_price / 12.0) * orig_balance * months_active

            est_close = offer_start + timedelta(days=paid_off_month * 30)
            closed_date = est_close if est_close <= end_window else pd.NaT

            records.append({
                "contract_id": f"HIST-{cid:06d}-{k+1}",
                "id": cid,
                "product": product,
                "offer_start_date": offer_start.date(),
                "price_plan_version": version,
                "tier": tier,
                "monthly_price": monthly_price,
                "orig_balance": orig_balance,
                "orig_tenure_months": orig_tenure,
                "paid_off_month": paid_off_month,
                "payoff_status": payoff_status,
                "months_active": months_active,
                "realized_revenue": realized_revenue,
                "final_paid_amount": float(orig_balance if pd.notna(closed_date) else 0.0),
                "closed_date": closed_date,
            })

    hist = pd.DataFrame.from_records(records)
    if not hist.empty and "segment" not in hist.columns and "segment" in customers.columns:
        hist = hist.merge(customers[["id", "segment"]], on="id", how="left")
    return hist

# ---------------------------------
# Empirical baseline rates from history (contracts per customer-year)
# ---------------------------------
def compute_baseline_rates_from_history(history: pd.DataFrame, customers: pd.DataFrame, years: int = 4) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame(0.0, index=SEGMENTS, columns=ALL_PRODUCTS)

    if "segment" not in history.columns:
        history = history.merge(customers[["id", "segment"]], on="id", how="left")

    seg_prod_counts = (
        history.groupby(["segment", "product"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=SEGMENTS, columns=ALL_PRODUCTS, fill_value=0)
    )
    seg_counts = customers["segment"].value_counts().reindex(SEGMENTS, fill_value=0)

    rates = pd.DataFrame(index=SEGMENTS, columns=ALL_PRODUCTS, dtype=float)
    for seg in SEGMENTS:
        denom = max(int(seg_counts.get(seg, 0)) * years, 1)
        for prod in ALL_PRODUCTS:
            val = float(seg_prod_counts.loc[seg, prod]) / denom
            rates.loc[seg, prod] = np.clip(val, 0.0, 0.5)
    return rates.fillna(0.0)

# ---------------------------------
# Personalized engine (best product×tier per customer)
# ---------------------------------
class PriceElasticityEngine:
    def __init__(
        self,
        tiers_by_product: Dict[str, Tuple[float, float, float]],
        selected_products: Tuple[Product, ...],
        baseline_rates_by_seg_prod: pd.DataFrame,   # empirical baseline
        seed: int = 7,
    ):
        self.tiers = tiers_by_product
        self.selected = list(selected_products)
        self.baseline_rates = baseline_rates_by_seg_prod.reindex(index=SEGMENTS, columns=ALL_PRODUCTS).fillna(0.0)
        self.tier_names = ["Low", "Mid", "High"]
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _tier_penalty_factor(tier: str, sensitivity) -> float:
        """Robust to None/NaN; clamps sensitivity to [0,1], defaults to 0.5."""
        try:
            s = float(sensitivity)
            if not np.isfinite(s):
                s = 0.5
        except Exception:
            s = 0.5
        s = float(np.clip(s, 0.0, 1.0))
        if tier == "Low":
            return 1.0 - 0.05 * s
        if tier == "Mid":
            return 1.0 - 0.15 * s
        return 1.0 - 0.30 * s  # High

    @staticmethod
    def _deciles_to_base_shares(row: pd.Series) -> Dict[str, float]:
        deciles = {
            "SePP": row["decile_SePP"],
            "TEPP": row["decile_TEPP"],
            "LOP":  row["decile_LOP"],
            "BT":   row["decile_BT"],
        }
        total = float(sum(deciles.values()))
        if total <= 0:
            return {k: 0.0 for k in deciles}
        return {k: (v / total) for k, v in deciles.items()}

    def _er_with_sensitivity_for_customer(self, row: pd.Series, sens_by_segment: Dict[str, float]):
        seg = row["segment"]
        sens = sens_by_segment.get(seg, 0.5)
        balance = row["balance"]
        tenure = row["tenure"]

        base_shares = self._deciles_to_base_shares(row)
        records = []
        for product in ALL_PRODUCTS:
            if product not in self.selected:
                continue

            base_rate_sp = float(self.baseline_rates.loc[seg, product])

            low, mid, high = self.tiers[product]
            for tier_name, price in zip(["Low", "Mid", "High"], (low, mid, high)):
                penalty = self._tier_penalty_factor(tier_name, sens)
                prob_adj = np.clip(base_rate_sp * base_shares[product] * max(0.0, penalty), 0.0, 1.0)
                er = (price / 12.0) * balance * tenure * prob_adj

                records.append({
                    "product": product,
                    "tier": tier_name,
                    "price": float(price),
                    "prob_adj": float(prob_adj),
                    "ER": float(er)
                })

        df = pd.DataFrame.from_records(records)
        if df.empty:
            return df, pd.Series(dtype=int)

        df_sorted = df.sort_values(["ER", "prob_adj", "price"], ascending=[False, False, True]).reset_index(drop=True)
        best_idx = df_sorted.index[:2]
        return df_sorted, best_idx

    def run(self, customers: pd.DataFrame, sens_by_segment: Dict[str, float]):
        enriched_rows = []

        for _, row in customers.iterrows():
            combos, top2_idx = self._er_with_sensitivity_for_customer(row, sens_by_segment)

            if combos.empty:
                offer1 = {"product": None, "tier": None, "ER": 0.0, "prob_adj": 0.0}
                offer2 = {"product": None, "tier": None, "ER": 0.0, "prob_adj": 0.0}
            else:
                o1 = combos.iloc[int(top2_idx[0])]
                offer1 = {"product": o1["product"], "tier": o1["tier"], "ER": float(o1["ER"]), "prob_adj": float(o1["prob_adj"])}
                if len(top2_idx) > 1:
                    o2 = combos.iloc[int(top2_idx[1])]
                    offer2 = {"product": o2["product"], "tier": o2["tier"], "ER": float(o2["ER"]), "prob_adj": float(o2["prob_adj"])}
                else:
                    offer2 = {"product": None, "tier": None, "ER": 0.0, "prob_adj": 0.0}

            enriched_rows.append({
                "id": row["id"],
                "segment": row["segment"],
                "balance": row["balance"],
                "tenure": row["tenure"],
                "decile_SePP": row.get("decile_SePP", np.nan),
                "decile_TEPP": row.get("decile_TEPP", np.nan),
                "decile_LOP": row.get("decile_LOP", np.nan),
                "decile_BT": row.get("decile_BT", np.nan),
                "offer1_product": offer1["product"],
                "offer1_tier": offer1["tier"],
                "offer1_ER": offer1["ER"],
                "offer1_prob_adj": offer1["prob_adj"],
                "offer2_product": offer2["product"],
                "offer2_tier": offer2["tier"],
                "offer2_ER": offer2["ER"],
                "offer2_prob_adj": offer2["prob_adj"],
            })

        enriched = pd.DataFrame(enriched_rows)

        rev_by_seg_personal = (
            enriched.groupby("segment")["offer1_ER"].sum()
            .reindex(SEGMENTS)
            .fillna(0.0)
        )
        rev_by_product_rank1 = (
            enriched.groupby("offer1_product")["offer1_ER"].sum()
            .reindex(ALL_PRODUCTS)
            .fillna(0.0)
        )
        enriched["expected_balance_takeup"] = enriched["balance"] * enriched["offer1_prob_adj"]
        total_expected_balance_takeup = float(enriched["expected_balance_takeup"].sum())

        return {
            "customers_enriched": enriched,
            "rev_by_segment_personalized": rev_by_seg_personal,
            "rev_by_product_rank1": rev_by_product_rank1,
            "total_expected_balance_takeup": total_expected_balance_takeup,
        }

# ---------------------------------
# BAU baseline (decile-biased → higher tier; no sensitivity intelligence)
# ---------------------------------
def _bau_decile_to_tier(decile: int) -> str:
    if decile >= 8:
        return "High"
    elif decile >= 5:
        return "Mid"
    else:
        return "Low"

_BAU_TIER_PENALTY = {
    "Low": 1.00,
    "Mid": 0.85,
    "High": 0.65,
}

def compute_baseline_ER_by_segment_bau_decile_biased(
    customers: pd.DataFrame,
    baseline_rates: pd.DataFrame,
    tiers_by_product: Dict[str, Tuple[float, float, float]],
    selected_products: Tuple[str, ...],
) -> pd.Series:
    rates = baseline_rates.reindex(index=SEGMENTS, columns=ALL_PRODUCTS).fillna(0.0)
    decile_cols = {
        "SePP": "decile_SePP",
        "TEPP": "decile_TEPP",
        "LOP":  "decile_LOP",
        "BT":   "decile_BT",
    }

    er_rows = []
    for _, row in customers.iterrows():
        seg = row["segment"]
        if seg not in SEGMENTS:
            continue

        decs = {p: int(row.get(decile_cols[p], 5)) for p in selected_products}
        tot = sum(decs.values()) or 1
        shares = {p: decs[p]/tot for p in selected_products}

        p_star = max(selected_products, key=lambda p: (decs[p], p))

        tier = _bau_decile_to_tier(decs[p_star])
        price_lookup = {"Low": 0, "Mid": 1, "High": 2}[tier]
        price = tiers_by_product[p_star][price_lookup]

        base_rate = float(rates.loc[seg, p_star])
        prob = np.clip(base_rate * shares[p_star] * _BAU_TIER_PENALTY[tier], 0.0, 1.0)

        er_i = (price / 12.0) * float(row["balance"]) * float(row["tenure"]) * prob
        er_rows.append((seg, er_i))

    df = pd.DataFrame(er_rows, columns=["segment", "ER"])
    return df.groupby("segment")["ER"].sum().reindex(SEGMENTS).fillna(0.0)

# ---------------------------------
# LLM init + helper
# ---------------------------------
def get_llm_client():
    if OpenAI is None:
        return None, "The `openai` package is not installed. `pip install openai` to enable the LLM agent."
    try:
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        return client, None
    except Exception as e:
        return None, f"Could not initialize LLM client: {e}"

def llm_answer(client, prompt: str, context: dict, one_line: bool = False) -> str:
    system = (
        "You are a pricing optimization assistant. Use the provided JSON context to answer questions "
        "about segments, products, prices, sensitivities, revenues, history, and customer-level offers. "
        "Be concise and actionable."
    )
    if one_line:
        system += " Always reply in one line."
    try:
        resp = client.chat.completions.create(
            model="llama3.2:3b",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Context JSON:\n{context}\n\nQuestion:\n{prompt}"}
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM error: {e}"

# ---------------------------------
# Agent 2 (posterior tracker) — fed by offers
# ---------------------------------
class PriceExperimenter:
    TIERS = ["Low", "Mid", "High"]

    def __init__(self, init_alpha=1.0, init_beta=1.0):
        from collections import defaultdict
        self.alpha = defaultdict(lambda: init_alpha)  # key = (segment, product, tier)
        self.beta  = defaultdict(lambda: init_beta)

    @staticmethod
    def _key(segment, product, tier):
        return (str(segment), str(product), str(tier))

    def record_outcome(self, segment, product, tier, took: bool):
        key = self._key(segment, product, tier)
        if took:
            self.alpha[key] += 1.0
        else:
            self.beta[key]  += 1.0

    def current_rates(self, segment, product):
        out = {}
        for t in self.TIERS:
            a = self.alpha[self._key(segment, product, t)]
            b = self.beta[self._key(segment, product, t)]
            out[t] = a / (a + b)
        return out

    def learned_sensitivity_for_segment(self, segment) -> float | None:
        vals = []
        for p in ALL_PRODUCTS:
            rates = self.current_rates(segment, p)
            low_rate  = rates.get("Low", 0.0)
            high_rate = rates.get("High", 0.0)
            if low_rate > 0:
                drop = 1.0 - (high_rate / max(low_rate, 1e-6))
                vals.append(np.clip(drop, 0.0, 1.0))
        if not vals:
            return None
        return float(np.mean(vals))

# ---------- Simulate post-performance offer history (BOOST & CAP + min_yes) ----------
def simulate_offer_hist(customers: pd.DataFrame,
                        engine_result: dict,
                        baseline_rates: pd.DataFrame,
                        tiers_by_product: Dict[str, Tuple[float,float,float]],
                        sens_by_segment: Dict[str, float],
                        seed: int = 3033,
                        max_cap: float = None,
                        boost: float = None,
                        min_yes: int = 40) -> pd.DataFrame:
    """
    Creates post-performance offer history with tunable take-up and enforces a minimum number
    of positive responses ('took' == 1). If total 'yes' < min_yes, randomly flip some 0s to 1s.
    Prob = [baseline(seg×prod) × decile share × tier penalty(sensitivity) × noise] × boost, then capped at max_cap.
    """
    rng = np.random.default_rng(seed)
    enr = engine_result["customers_enriched"].copy()
    if enr.empty:
        return pd.DataFrame()

    # pull tuning from session (if provided)
    if max_cap is None:
        max_cap = float(st.session_state.get("sim_max_cap", 0.40))
    if boost is None:
        boost = float(st.session_state.get("sim_boost", 2.0))

    def tier_penalty(tier: str, sens_val) -> float:
        # robust sensitivity handling
        try:
            s = float(sens_val)
            if not np.isfinite(s):
                s = 0.5
        except Exception:
            s = 0.5
        s = float(np.clip(s, 0.0, 1.0))
        return {"Low": 1.0 - 0.05*s, "Mid": 1.0 - 0.15*s, "High": 1.0 - 0.30*s}[tier]

    rows = []
    for _, r in enr.iterrows():
        seg = r["segment"]
        bal = float(r["balance"])
        ten = int(r["tenure"])

        # Rank-1
        p1 = str(r["offer1_product"]); t1 = str(r["offer1_tier"])

        # Alt tier within same product
        t_candidates = [t for t in ["Low","Mid","High"] if t != t1]
        t_alt_same = t_candidates[0] if t_candidates else t1

        # Rank-2 (if any)
        p2 = str(r.get("offer2_product")) if pd.notna(r.get("offer2_product")) else None
        t2 = str(r.get("offer2_tier")) if pd.notna(r.get("offer2_tier")) else None

        # Assignment: 80% rank1, 10% same product alt tier, 10% rank-2
        u = rng.random()
        if u < 0.80 or p2 is None or t2 is None:
            product, tier = p1, t1
        elif u < 0.90:
            product, tier = p1, t_alt_same
        else:
            product, tier = p2, t2

        base_rate = float(baseline_rates.loc[seg, product])

        # decile share for chosen product
        decs = {"SePP": r.get("decile_SePP", 5), "TEPP": r.get("decile_TEPP", 5),
                "LOP":  r.get("decile_LOP", 5),  "BT":   r.get("decile_BT", 5)}
        tot = sum(decs.values()) or 1.0
        share = float(decs.get(product, 0)) / tot

        sens_val = sens_by_segment.get(seg, 0.5)
        penalty = tier_penalty(tier, sens_val)

        # base probability × noise
        p_resp = np.clip(base_rate * share * max(penalty, 0.0), 0.0, 1.0)
        p_resp *= float(np.clip(rng.normal(1.0, 0.10), 0.5, 1.5))  # ±10% noise

        # BOOST and CAP
        p_resp = float(np.clip(p_resp * boost, 0.0, max_cap))

        took = int(rng.random() < p_resp)

        low, mid, high = tiers_by_product[product]
        price = {"Low": low, "Mid": mid, "High": high}[tier]

        rows.append({
            "id": int(r["id"]),
            "segment": seg,
            "product": product,
            "tier": tier,
            "price": float(price),
            "balance": bal,
            "tenure": ten,
            "took": took,
            "p_est": p_resp,
            "source": "simulated_offers_boosted"
        })

    df = pd.DataFrame(rows)

    # ---- Enforce minimum number of 'yes' responses ----
    current_yes = int(df["took"].sum())
    if current_yes < min_yes:
        shortfall = min_yes - current_yes
        no_idx = df.index[df["took"] == 0].to_list()
        if no_idx:
            n_flip = min(shortfall, len(no_idx))
            rs = np.random.RandomState(int(rng.integers(0, 2**31 - 1)))
            flip_idx = pd.Index(no_idx).to_series().sample(n=n_flip, random_state=rs).index
            df.loc[flip_idx, "took"] = 1

    return df

# ---------------------------------
# Session init
# ---------------------------------
if "customers" not in st.session_state:
    st.session_state.customers = SegmentAgent().simulate()
if "price_archive" not in st.session_state:
    st.session_state.price_archive = build_price_archive()
if "history" not in st.session_state:
    st.session_state.history = simulate_history(st.session_state.customers, st.session_state.price_archive)
if "experimenter" not in st.session_state:
    st.session_state.experimenter = PriceExperimenter()
if "use_learned_sensitivity" not in st.session_state:
    st.session_state.use_learned_sensitivity = False
if "offer_hist" not in st.session_state:
    st.session_state.offer_hist = pd.DataFrame()
# default simulator tuning
if "sim_max_cap" not in st.session_state:
    st.session_state.sim_max_cap = 0.40
if "sim_boost" not in st.session_state:
    st.session_state.sim_boost = 2.0
if "min_yes" not in st.session_state:
    st.session_state.min_yes = 40
if "seed" not in st.session_state:
    st.session_state.seed = 7

# ---------------------------------
# Sidebar: product selection + price tiers + SIMULATOR TUNING
# ---------------------------------
with st.sidebar:
    st.header("⚙️ Controls")

    seed = st.number_input("Random seed (engine/history/offers)", value=int(st.session_state.seed), step=1)
    st.session_state.seed = int(seed)

    if st.button("🔁 Regenerate 100 customers + history"):
        st.session_state.customers = SegmentAgent(seed=int(seed)).simulate()
        st.session_state.price_archive = build_price_archive()
        st.session_state.history = simulate_history(st.session_state.customers, st.session_state.price_archive, seed=int(seed)+4)
        st.session_state.offer_hist = pd.DataFrame()  # clear; will re-simulate
        st.session_state.learned_sensitivity_map = None
        st.session_state.use_learned_sensitivity = False

    # --- Simulator response tuning ---
    st.subheader("📈 Simulator Response Tuning")
    sim_max_cap = st.slider("Max take-up cap", 0.10, 0.60, float(st.session_state.sim_max_cap), 0.01,
                            help="Hard cap applied to simulated response probabilities (default 0.40)")
    sim_boost   = st.slider("Boost factor", 0.5, 5.0, float(st.session_state.sim_boost), 0.1,
                            help="Multiplies model response probs before capping (default 2.0)")
    min_yes     = st.slider("Minimum 'yes' count (sim)", 0, 200, int(st.session_state.min_yes), 1,
                            help="Guarantee at least this many took=1 in simulated offers")
    st.session_state.sim_max_cap = float(sim_max_cap)
    st.session_state.sim_boost   = float(sim_boost)
    st.session_state.min_yes     = int(min_yes)

    st.divider()
    st.subheader("🎯 Products included")
    selected_products = tuple(
        st.multiselect(
            "Choose which products to model",
            options=list(ALL_PRODUCTS),
            default=list(ALL_PRODUCTS)
        )
    )
    if not selected_products:
        st.warning("Select at least one product to proceed.")
        st.stop()

    st.subheader("💸 Price tiers per product")
    tiers_by_product: Dict[str, Tuple[float, float, float]] = {}
    for p in selected_products:
        dlow, dmid, dhigh = DEFAULT_TIERS[p]
        st.markdown(f"**{p}**")
        c1, c2, c3 = st.columns(3)
        with c1: low = st.number_input(f"{p} Low", value=float(dlow), step=0.1, format="%.2f", key=f"low_{p}")
        with c2: mid = st.number_input(f"{p} Mid", value=float(dmid), step=0.1, format="%.2f", key=f"mid_{p}")
        with c3: high = st.number_input(f"{p} High", value=float(dhigh), step=0.1, format="%.2f", key=f"high_{p}")
        tiers_by_product[p] = (low, mid, high)
        st.divider()

# ---------------------------------
# TABS  (added new plain-English tab at the end)
# ---------------------------------
tab_dash, tab_flow, tab_lineage, tab_layman, tab_expts, tab_agent2, tab_plain = st.tabs(
    ["📊 Dashboard", "🗺️ Workflow Graph", "🧬 Data Lineage & Descriptions", "🧾 Pricing Flow (Simple Example)",
     "🧪 Experiments (Simulated Offers)", "🧮 Agent 2 — Simple Metrics", "🧠 How to Use (Plain-English)"]
)

# ===== DASHBOARD =====
with tab_dash:
    # --- LLM at very top ---
    top_llm_container = st.container()

    customers = st.session_state.customers
    history = st.session_state.history

    seg_counts = customers["segment"].value_counts().reindex(SEGMENTS, fill_value=0)

    st.markdown("---")
    st.subheader("⚖️ Price Sensitivity by Segment (0–1)")
    b1, b2, b3 = st.columns(3)
    with b1:
        sens_gamer = st.slider("Gamer", 0.0, 1.0, 0.30, 0.05, help="0 = no sensitivity, 1 = highly sensitive", key="sens_gamer")
    with b2:
        sens_oppty = st.slider("Opportunity", 0.0, 1.0, 0.60, 0.05, key="sens_oppty")
    with b3:
        sens_mustsave = st.slider("Must Save", 0.0, 1.0, 0.90, 0.05, key="sens_mustsave")

    # Actual (learned) sensitivity metrics (from Agent 2 once available)
    st.markdown("**Actual (learned) sensitivity from offers**")
    m1, m2, m3 = st.columns(3)
    learned_map = st.session_state.get("learned_sensitivity_map", None)
    learned_gamer = (learned_map or {}).get("Gamer", None)
    learned_oppty = (learned_map or {}).get("Opportunity", None)
    learned_msave = (learned_map or {}).get("Must Save", None)
    with m1:
        st.metric("Gamer — Actual sensitivity", f"{learned_gamer:.2f}" if learned_gamer is not None else "—")
    with m2:
        st.metric("Opportunity — Actual sensitivity", f"{learned_oppty:.2f}" if learned_oppty is not None else "—")
    with m3:
        st.metric("Must Save — Actual sensitivity", f"{learned_msave:.2f}" if learned_msave is not None else "—")

    # Empirical baseline rates from history
    baseline_rates = compute_baseline_rates_from_history(history, customers, years=4)

    # Choose sensitivities (sliders or learned)
    sens_by_segment = {
        "Gamer": float(st.session_state.get("sens_gamer", 0.30)),
        "Opportunity": float(st.session_state.get("sens_oppty", 0.60)),
        "Must Save": float(st.session_state.get("sens_mustsave", 0.90))
    }

    # If Agent 2 has learned sensitivities, prefer them automatically
    if learned_map:
        sens_by_segment = {
            "Gamer":      float(learned_map.get("Gamer",      sens_by_segment["Gamer"])      or sens_by_segment["Gamer"]),
            "Opportunity":float(learned_map.get("Opportunity",sens_by_segment["Opportunity"]) or sens_by_segment["Opportunity"]),
            "Must Save":  float(learned_map.get("Must Save",  sens_by_segment["Must Save"])  or sens_by_segment["Must Save"]),
        }
        st.info(f"Using Agent-2 learned sensitivities in the engine: "
                f"{ {k: (None if v is None else round(float(v),2)) for k,v in learned_map.items()} }")

    # BAU Baseline ER by segment
    baseline_ER_by_segment = compute_baseline_ER_by_segment_bau_decile_biased(
        customers=customers,
        baseline_rates=baseline_rates,
        tiers_by_product=tiers_by_product,
        selected_products=selected_products,
    )

    # RUN: personalized engine
    engine = PriceElasticityEngine(
        tiers_by_product=tiers_by_product,
        selected_products=selected_products,
        baseline_rates_by_seg_prod=baseline_rates,
        seed=7,
    )
    engine_result = engine.run(customers, sens_by_segment)
    st.session_state.price_elasticity_engine = engine_result

    # --- If we don't yet have offer_hist, simulate it now (boosted/capped/min-yes) and FEED Agent 2 ---
    if st.session_state.offer_hist.empty:
        st.session_state.offer_hist = simulate_offer_hist(
            customers=customers,
            engine_result=engine_result,
            baseline_rates=baseline_rates,
            tiers_by_product=tiers_by_product,
            sens_by_segment=sens_by_segment,
            seed=int(st.session_state.get("seed", 7)) + 101,
            min_yes=int(st.session_state.get("min_yes", 40)),
        )
        # Feed to Agent-2 and compute learned sensitivity
        from collections import defaultdict
        exp = st.session_state.experimenter = PriceExperimenter()
        for _, r in st.session_state.offer_hist.iterrows():
            exp.record_outcome(r["segment"], r["product"], r["tier"], bool(r["took"]))
        learned_map = {seg: exp.learned_sensitivity_for_segment(seg) for seg in SEGMENTS}
        st.session_state.learned_sensitivity_map = learned_map
        st.session_state.use_learned_sensitivity = True

    # --- LLM block ---
    with top_llm_container:
        st.markdown("### 🤖 Ask the LLM about this dashboard")
        client, llm_err = get_llm_client()
        if llm_err:
            st.error(llm_err)
        else:
            ctx = {
                "selected_products": list(selected_products),
                "tiers_by_product": {
                    p: {"low": tiers_by_product[p][0], "mid": tiers_by_product[p][1], "high": tiers_by_product[p][2]}
                    for p in selected_products
                },
                "sensitivities": sens_by_segment,
                "segment_counts": customers["segment"].value_counts().to_dict(),
                "ER_by_segment_personalized": {k: float(v) for k, v in engine_result["rev_by_segment_personalized"].to_dict().items()},
                "ER_by_segment_baseline_BAU": {k: float(v) for k, v in baseline_ER_by_segment.to_dict().items() },
                "offer_hist_summary": {
                    "rows": len(st.session_state.offer_hist),
                    "overall_response": float(st.session_state.offer_hist["took"].mean()) if not st.session_state.offer_hist.empty else 0.0,
                    "sim_max_cap": float(st.session_state.sim_max_cap),
                    "sim_boost": float(st.session_state.sim_boost),
                    "min_yes": int(st.session_state.min_yes),
                }
            }
            qcol1, qcol2 = st.columns([3, 1])
            with qcol1:
                user_q = st.text_input(
                    "Ask: “Which segment benefits most?”, “Where is BAU weakest?”, “What tier wins for Gamers?”",
                    value=""
                )
            with qcol2:
                one_line = st.checkbox("One-line answer", value=False)
            if st.button("Ask the LLM", use_container_width=True):
                if not user_q.strip():
                    st.warning("Type a question first.")
                else:
                    ans = llm_answer(client, user_q.strip(), ctx, one_line=one_line)
                    st.write("**LLM:** ", ans)

    # ---- Row 1: three panels ----
    st.markdown("---")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("👥 Customers by Segment")
        st.bar_chart(seg_counts.rename("count"), use_container_width=True)

    with c2:
        st.subheader("🧭 History: Takeups by Segment × Product")
        if history.empty:
            st.info("No historical records.")
        else:
            seg_prod_counts = (
                history.groupby(["segment", "product"])
                .size()
                .reset_index(name="count")
                .replace({"segment": {None: "Unknown"}})
            )
            seg_prod_counts = (
                seg_prod_counts
                .pivot(index="segment", columns="product", values="count")
                .reindex(index=SEGMENTS, columns=ALL_PRODUCTS, fill_value=0)
                .stack()
                .reset_index()
            )
            seg_prod_counts.columns = ["segment", "product", "count"]

            chart = (
                alt.Chart(seg_prod_counts)
                .mark_bar()
                .encode(
                    x=alt.X("segment:N", title="Segment", axis=alt.Axis(labelAngle=0)),
                    xOffset=alt.X("product:N", sort=list(ALL_PRODUCTS)),
                    y=alt.Y("count:Q", title="Historical Takeups"),
                    color=alt.Color("product:N", title="Product", scale=alt.Scale(domain=list(ALL_PRODUCTS))),
                    tooltip=[alt.Tooltip("segment:N"), alt.Tooltip("product:N"), alt.Tooltip("count:Q", format=",")]
                )
                .properties(height=340)
            )
            labels = (
                alt.Chart(seg_prod_counts)
                .mark_text(dy=-6)
                .encode(
                    x=alt.X("segment:N"),
                    xOffset=alt.X("product:N", sort=list(ALL_PRODUCTS)),
                    y=alt.Y("count:Q"),
                    text=alt.Text("count:Q", format=","),
                    color=alt.value("#000")
                )
            )
            st.altair_chart(chart + labels, use_container_width=True)

    with c3:
        st.subheader("📦 History: Total Takeups by Product")
        if history.empty:
            st.info("No historical records.")
        else:
            by_prod = history["product"].value_counts().reindex(ALL_PRODUCTS, fill_value=0).reset_index()
            by_prod.columns = ["product", "count"]
            chart = (
                alt.Chart(by_prod)
                .mark_bar()
                .encode(
                    x=alt.X("product:N", title="Product"),
                    y=alt.Y("count:Q", title="Historical Takeups"),
                    tooltip=[alt.Tooltip("product:N"), alt.Tooltip("count:Q", format=",")]
                )
                .properties(height=340)
            )
            labels = (
                alt.Chart(by_prod)
                .mark_text(dy=-6)
                .encode(
                    x=alt.X("product:N"),
                    y=alt.Y("count:Q"),
                    text=alt.Text("count:Q", format=","),
                    color=alt.value("#000")
                )
            )
            st.altair_chart(chart + labels, use_container_width=True)

    # ---- Bottom row: ER comparison + product ER + baseline rates ----
    left_col, mid_col, right_col = st.columns(3)

    with left_col:
        st.subheader("💼 Segment ER — BAU (Decile-biased) vs Personalized")
        comparison_df = pd.DataFrame({
            "BAU_ER": baseline_ER_by_segment,
            "Personalized_ER": engine_result["rev_by_segment_personalized"],
        }).fillna(0.0).reindex(SEGMENTS)
        plot_df = comparison_df.copy()
        plot_df["segment"] = plot_df.index
        long_df = plot_df.melt(id_vars="segment", var_name="metric", value_name="value")

        bars = (
            alt.Chart(long_df)
            .mark_bar()
            .encode(
                x=alt.X("segment:N", title="Segment", axis=alt.Axis(labelAngle=0)),
                xOffset=alt.X("metric:N", sort=["Personalized_ER", "BAU_ER"]),
                y=alt.Y("value:Q", title="Total Expected Revenue", scale=alt.Scale(nice=True, padding=12)),
                color=alt.Color(
                    "metric:N",
                    sort=["Personalized_ER", "BAU_ER"],
                    title="Scenario",
                    scale=alt.Scale(domain=["Personalized_ER", "BAU_ER"])
                ),
                tooltip=[
                    alt.Tooltip("segment:N", title="Segment"),
                    alt.Tooltip("metric:N", title="Scenario"),
                    alt.Tooltip("value:Q", title="Revenue", format=",.0f"),
                ],
            )
            .properties(height=340)
        )
        labels = (
            alt.Chart(long_df)
            .mark_text(dy=-6)
            .encode(
                x=alt.X("segment:N"),
                xOffset=alt.X("metric:N", sort=["Personalized_ER", "BAU_ER"]),
                y=alt.Y("value:Q"),
                text=alt.Text("value:Q", format=",.0f"),
                color=alt.value("#000"),
            )
        )
        st.altair_chart(bars + labels, use_container_width=True)

    with mid_col:
        total_balance_takeup = engine_result["total_expected_balance_takeup"]
        st.subheader("💰 Personalized: Takeups & ER by Product (Rank-1)")
        st.markdown(f"**Expected balance takeup:** {total_balance_takeup:,.0f}")

        prod_rev = engine_result["rev_by_product_rank1"].rename("Total ER")
        prod_rev_df = prod_rev.reset_index()
        prod_rev_df.columns = ["product", "Total ER"]
        prod_bars = (
            alt.Chart(prod_rev_df)
            .mark_bar()
            .encode(
                x=alt.X("product:N", title="Product"),
                y=alt.Y("Total ER:Q", title="Total Expected Revenue", scale=alt.Scale(nice=True, padding=12)),
                tooltip=[
                    alt.Tooltip("product:N", title="Product"),
                    alt.Tooltip("Total ER:Q", title="Revenue", format=",.0f"),
                ],
            )
            .properties(height=340)
        )
        prod_labels = (
            alt.Chart(prod_rev_df)
            .mark_text(dy=-6)
            .encode(
                x=alt.X("product:N"),
                y=alt.Y("Total ER:Q"),
                text=alt.Text("Total ER:Q", format=",.0f"),
                color=alt.value("#000"),
            )
        )
        st.altair_chart(prod_bars + prod_labels, use_container_width=True)

    with right_col:
        st.subheader("📈 Empirical Baseline Response Rate — Segment × Product (from 4y history)")
        rate_df = compute_baseline_rates_from_history(history, customers, years=4)
        rate_df = rate_df.reindex(SEGMENTS)[list(ALL_PRODUCTS)]
        rate_plot = rate_df.copy()
        rate_plot["segment"] = rate_plot.index
        long_rate = rate_plot.melt(id_vars="segment", var_name="product", value_name="rate")

        rate_bars = (
            alt.Chart(long_rate)
            .mark_bar()
            .encode(
                x=alt.X("segment:N", title="Segment", axis=alt.Axis(labelAngle=0)),
                xOffset=alt.X("product:N", sort=list(ALL_PRODUCTS)),
                y=alt.Y("rate:Q", title="Baseline Response Rate", axis=alt.Axis(format="%")),
                color=alt.Color("product:N", title="Product", scale=alt.Scale(domain=list(ALL_PRODUCTS))),
                tooltip=[
                    alt.Tooltip("segment:N", title="Segment"),
                    alt.Tooltip("product:N", title="Product"),
                    alt.Tooltip("rate:Q", title="Rate", format=".2%"),
                ],
            )
            .properties(height=340)
        )
        rate_labels = (
            alt.Chart(long_rate)
            .mark_text(dy=-6)
            .encode(
                x=alt.X("segment:N"),
                xOffset=alt.X("product:N", sort=list(ALL_PRODUCTS)),
                y=alt.Y("rate:Q"),
                text=alt.Text("rate:Q", format=".2%"),
                color=alt.value("#000"),
            )
        )
        st.altair_chart(rate_bars + rate_labels, use_container_width=True)

# ===== WORKFLOW GRAPH =====
with tab_flow:
    st.subheader("🗺️ Workflow Graph")
    dot = Digraph("workflow", format="png")
    dot.attr(rankdir="LR", fontsize="11", labelloc="t")
    dot.attr("node", shape="box", style="rounded", fontsize="11")

    with dot.subgraph(name="cluster_inputs") as c:
        c.attr(label="Inputs", color="#999999")
        c.node("inp1", "Selected Products & 3 Tiers\n(SePP, TEPP, LOP, BT)")
        c.node("inp2", "Price Sensitivity by Segment\n(0–1 sliders)\n+ Simulator Boost/Cap + Min Yes")

    with dot.subgraph(name="cluster_seg") as c:
        c.attr(label="Agent 1: SegmentAgent", color="#999999")
        c.node("seg1", "Simulate 100 Customers\n+ deciles, balance, tenure\n→ segment")

    with dot.subgraph(name="cluster_hist") as c:
        c.attr(label="Customer History (4y)", color="#999999")
        c.node("hist1", "Contracts per customer:\nproduct, tier, price,\ntenure, payoff, revenue")

    with dot.subgraph(name="cluster_rates") as c:
        c.attr(label="Empirical Baseline Rates", color="#999999")
        c.node("rate1", "Compute: rate(seg×prod)\nfrom 4y history")

    with dot.subgraph(name="cluster_engine") as c:
        c.attr(label="Personalized Engine", color="#999999")
        c.node("eng1", "Prob = rate(seg×prod)\n× decile share × tier penalty\n(sensitivity-aware)")
        c.node("eng2", "Pick Rank-1 (max ER)\nper customer")

    with dot.subgraph(name="cluster_offers") as c:
        c.attr(label="Simulated Offers (Post-Performance)", color="#999999")
        c.node("off1", "offer_hist (80% rank1,\n10% alt tier, 10% rank-2)\nBOOST+CAP + Min Yes")

    with dot.subgraph(name="cluster_agent2") as c:
        c.attr(label="Agent 2: Simple Metrics", color="#999999")
        c.node("a2m", "Response by seg×prod×tier\nLearned sensitivity from offers\n→ Feed to Dashboard (optional)")

    with dot.subgraph(name="cluster_out") as c:
        c.attr(label="Visuals & Decisions", color="#999999")
        c.node("out1", "Dashboard: ER by segment — BAU vs Personalized")
        c.node("out2", "History visuals & LLM Q&A")
        c.node("out3", "Agent 2 charts from offers")

    dot.edge("seg1", "hist1")
    dot.edge("hist1", "rate1")
    dot.edge("rate1", "eng1")
    dot.edge("eng1", "eng2")
    dot.edge("eng2", "off1")
    dot.edge("off1", "a2m")
    dot.edge("a2m", "out3")
    dot.edge("a2m", "out1")
    dot.edge("rate1", "out2")
    st.graphviz_chart(dot, use_container_width=True)

# ===== DATA LINEAGE & DESCRIPTIONS (with Data Workflow graph) =====
with tab_lineage:
    st.subheader("🧬 Data Lineage & Descriptions")

    st.markdown("""
**1) Agent 1 → `customers` (simulated)**
- 100 customers with: `id`, `spend_last6month`, `paymentlast6month`, `BT_taker`, `Instal_taker`,
  `balance` (5k–15k), `tenure` (6–36m), product deciles `decile_SePP/TEPP/LOP/BT`, and derived `segment`.

**2) `price_archive` (4 years)**
- Yearly price book per product: `low_price`, `mid_price`, `high_price`.

**3) `history` (4-year contracts)**
- Synthetic past contracts per customer with `product`, `tier`, `monthly_price`, `orig_balance`, `orig_tenure_months`,
  payoff info and realized revenue. Joined with `segment`.

**4) Empirical Baseline Rates**
- From `history`: counts by `segment×product` ÷ (segment population × years) → baseline response rates (clipped to [0,0.5]).

**5) Personalized Engine**
- For each customer, compute ER for all product×tier using:
  `ER = (price/12) × balance × tenure × [baseline(seg×prod) × decile share × tier penalty(sensitivity)]`.
- Pick Rank-1 (and Rank-2). Aggregate to segment & product totals.

**6) Simulated Offers → `offer_hist` (post-performance)**
- Automatically generated with **BOOST** (multiplier), **CAP** (max take-up), and **Min Yes** (guaranteed takers).
- Assignment: 80% rank-1, 10% same product alt tier, 10% rank-2. `took` ~ Bernoulli(probability with noise).

**7) Agent 2 — Learned Sensitivity**
- From `offer_hist`, infer price sensitivity per segment via Low vs High response deltas.
- Auto-feeds back into Dashboard (engine uses learned sensitivities when available).
""")

    st.markdown("#### 🔗 Data Workflow (Lineage Graph)")
    dot2 = Digraph("data_lineage", format="png")
    dot2.attr(rankdir="TB", fontsize="11", labelloc="t")
    dot2.attr("node", shape="box", style="rounded", fontsize="11")

    dot2.node("cust", "Agent 1: customers\n(id, deciles, balance, tenure, segment)")
    dot2.node("pbook", "price_archive (4y)\n(low/mid/high per product)")
    dot2.node("hist", "history (4y contracts)\n(product, tier, price, tenure, payoff, revenue)")
    dot2.node("rates", "baseline rates\n(segment × product)")
    dot2.node("engine", "PriceElasticityEngine\n(ER for product×tier)")
    dot2.node("enriched", "customers_enriched\n(rank-1/2, prob_adj, ER)")
    dot2.node("offers", "offer_hist (simulated)\n(product, tier, price, took)")
    dot2.node("agent2", "Agent 2 learned\nsensitivity by segment")
    dot2.node("dash", "Dashboard visuals\n(BAU vs Personalized)")

    dot2.edge("cust", "hist")
    dot2.edge("pbook", "hist")
    dot2.edge("hist", "rates")
    dot2.edge("cust", "engine")
    dot2.edge("rates", "engine")
    dot2.edge("engine", "enriched")
    dot2.edge("enriched", "offers")
    dot2.edge("offers", "agent2")
    dot2.edge("agent2", "engine")
    dot2.edge("engine", "dash")
    dot2.edge("rates", "dash")
    st.graphviz_chart(dot2, use_container_width=True)

# ===== LAYMAN EXAMPLE =====
with tab_layman:
    st.subheader("🧾 Pricing Flow — Simple Example (Layman Terms)")
    cust = st.session_state.customers.iloc[0].to_dict()
    seg = cust["segment"]
    bal = cust["balance"]
    ten = cust["tenure"]
    decs = { "SePP": cust["decile_SePP"], "TEPP": cust["decile_TEPP"], "LOP": cust["decile_LOP"], "BT": cust["decile_BT"] }
    st.markdown(f"""
**Customer 1 snapshot**
- Segment: **{seg}**
- Balance: **{bal:,.0f}**
- Tenure: **{ten}** months
- Product deciles: **SePP {decs['SePP']}**, **TEPP {decs['TEPP']}**, **LOP {decs['LOP']}**, **BT {decs['BT']}**

**What happens?**
1. Baseline (BAU) tends to push higher tiers if decile is high — that can **hurt response**.
2. Personalization matches **product × price tier** to the segment’s **price sensitivity**, maximizing **expected revenue**.
3. We then generate **post-performance offers** (with BOOST, CAP, and Min Yes) and use **observed response** to learn real sensitivity.
""")

# ===== EXPERIMENTS (SIMULATED OFFERS) =====
with tab_expts:
    st.subheader("🧪 Experiments — Simulated Post-Performance Offers")
    st.markdown(
        "We auto-generate a realistic `offer_hist` from the current engine suggestions, history-driven baseline rates, "
        "segment sensitivities, and your **Boost/Cap/Min-Yes** settings. This is used by Agent-2."
    )

    customers = st.session_state.customers
    history = st.session_state.history
    baseline_rates = compute_baseline_rates_from_history(history, customers, years=4)
    sens_by_segment = {
        "Gamer": float(st.session_state.get("sens_gamer", 0.30)),
        "Opportunity": float(st.session_state.get("sens_oppty", 0.60)),
        "Must Save": float(st.session_state.get("sens_mustsave", 0.90))
    }
    # prefer learned sensitivities if present
    learned_map = st.session_state.get("learned_sensitivity_map", None)
    if learned_map:
        sens_by_segment = {
            "Gamer":      float(learned_map.get("Gamer",      sens_by_segment["Gamer"])      or sens_by_segment["Gamer"]),
            "Opportunity":float(learned_map.get("Opportunity",sens_by_segment["Opportunity"]) or sens_by_segment["Opportunity"]),
            "Must Save":  float(learned_map.get("Must Save",  sens_by_segment["Must Save"])  or sens_by_segment["Must Save"]),
        }

    engine_result = st.session_state.price_elasticity_engine

    c1, c2 = st.columns([1,1])
    with c1:
        if st.button("♻️ Re-simulate offer history now", use_container_width=True):
            st.session_state.offer_hist = simulate_offer_hist(
                customers=customers,
                engine_result=engine_result,
                baseline_rates=baseline_rates,
                tiers_by_product=tiers_by_product,
                sens_by_segment=sens_by_segment,
                seed=int(st.session_state.get("seed", 7)) + 202,
                min_yes=int(st.session_state.get("min_yes", 40)),
            )
            # Feed to Agent-2 and compute learned sensitivity
            exp = st.session_state.experimenter = PriceExperimenter()
            for _, r in st.session_state.offer_hist.iterrows():
                exp.record_outcome(r["segment"], r["product"], r["tier"], bool(r["took"]))
            learned_map = {seg: exp.learned_sensitivity_for_segment(seg) for seg in SEGMENTS}
            st.session_state.learned_sensitivity_map = learned_map
            st.session_state.use_learned_sensitivity = True
            st.success(
                f"Re-simulated and fed into Agent-2 "
                f"(Boost={st.session_state.sim_boost}, Cap={st.session_state.sim_max_cap:.2f}, Min-Yes={st.session_state.min_yes})."
            )

    with c2:
        st.info("Adjust **Boost/Cap/Min-Yes** in the sidebar to change take-up intensity and guaranteed takers.")

    # show preview
    if st.session_state.offer_hist.empty:
        st.warning("No offers yet — visit the Dashboard once, or click the button above to simulate.")
    else:
        st.markdown("#### Preview of `offer_hist` (top 12)")
        st.dataframe(st.session_state.offer_hist.head(12), use_container_width=True)

# ===== AGENT 2 — SIMPLE METRICS (fixed layered+faceted charts) =====
with tab_agent2:
    st.subheader("🧮 Agent 2 — Simple Metrics & Charts (from offers)")

    offers = st.session_state.offer_hist.copy()
    if offers.empty:
        st.info("No offer_hist available yet. Go to the **Dashboard** or the **Experiments** tab to simulate it.")
        st.stop()

    # Normalize
    keep = ["id","segment","product","tier","price","balance","tenure","took"]
    missing = [c for c in keep if c not in offers.columns]
    if missing:
        st.error(f"Offers table is missing columns: {missing}")
        st.stop()

    offers["segment"] = offers["segment"].astype(str)
    offers["product"] = offers["product"].astype(str)
    offers["tier"] = offers["tier"].astype(str).str.title()
    offers = offers[
        offers["segment"].isin(SEGMENTS) &
        offers["product"].isin(ALL_PRODUCTS) &
        offers["tier"].isin(["Low","Mid","High"])
    ]

    # -------- Simple metrics --------
    c1, c2, c3, c4 = st.columns(4)
    total_offers = len(offers)
    total_takes  = int(offers["took"].sum())
    overall_rate = (total_takes / total_offers) if total_offers else 0.0
    seg_covered  = offers["segment"].nunique()

    c1.metric("Total offers", f"{total_offers:,}")
    c2.metric("Total takes", f"{total_takes:,}")
    c3.metric("Overall response", f"{overall_rate:.2%}")
    c4.metric("Segments covered", f"{seg_covered}/3")

    st.markdown("---")

    # -------- FIXED CHART 1: Response rate — layer then facet (height on children) --------
    st.subheader("Response rate — Segment × Product (grouped by Tier)")
    resp = (
        offers.groupby(["segment","product","tier"])
        .agg(n=("took","size"), takeups=("took","sum"))
        .reset_index()
    )
    resp["resp_rate"] = resp["takeups"] / resp["n"]
    resp_nonzero = resp[resp["n"] > 0].copy()

    base_rr = alt.Chart(resp_nonzero).encode(
        x=alt.X("product:N", title="Product", sort=list(ALL_PRODUCTS)),
        xOffset=alt.X("tier:N", sort=["Low","Mid","High"], title="Tier"),
        y=alt.Y("resp_rate:Q", title="Response rate", axis=alt.Axis(format="%")),
        color=alt.Color("tier:N", title="Tier", scale=alt.Scale(domain=["Low","Mid","High"])),
        tooltip=[
            alt.Tooltip("segment:N"),
            alt.Tooltip("product:N"),
            alt.Tooltip("tier:N"),
            alt.Tooltip("n:Q", title="N"),
            alt.Tooltip("resp_rate:Q", title="Rate", format=".2%")
        ]
    )
    bars_rr   = base_rr.mark_bar().properties(height=320)
    labels_rr = base_rr.mark_text(dy=-6).encode(text=alt.Text("resp_rate:Q", format=".1%")).properties(height=320)
    chart1_layered_faceted = alt.layer(bars_rr, labels_rr).facet(
        column=alt.Column("segment:N", title="Segment", sort=SEGMENTS, header=alt.Header(labelOrient="top"))
    ).resolve_scale(y="shared")
    st.altair_chart(chart1_layered_faceted, use_container_width=True)

    # -------- FIXED CHART 2: Counts — layer then facet (height on children) --------
    st.subheader("Offer counts — Segment × Product (grouped by Tier)")
    base_ct = alt.Chart(resp_nonzero).encode(
        x=alt.X("product:N", title="Product", sort=list(ALL_PRODUCTS)),
        xOffset=alt.X("tier:N", sort=["Low","Mid","High"], title="Tier"),
        y=alt.Y("n:Q", title="Offers"),
        color=alt.Color("tier:N", title="Tier", scale=alt.Scale(domain=["Low","Mid","High"])),
        tooltip=[
            alt.Tooltip("segment:N"),
            alt.Tooltip("product:N"),
            alt.Tooltip("tier:N"),
            alt.Tooltip("n:Q", title="Offers")
        ]
    )
    bars_ct   = base_ct.mark_bar().properties(height=320)
    labels_ct = base_ct.mark_text(dy=-6).encode(text=alt.Text("n:Q", format=",")).properties(height=320)
    chart2_layered_faceted = alt.layer(bars_ct, labels_ct).facet(
        column=alt.Column("segment:N", title="Segment", sort=SEGMENTS, header=alt.Header(labelOrient="top"))
    ).resolve_scale(y="shared")
    st.altair_chart(chart2_layered_faceted, use_container_width=True)

    # -------- Learned sensitivity (simple) per segment --------
    st.subheader("Learned price sensitivity (simple) by segment")
    sens_rows = []
    for seg in SEGMENTS:
        sub = resp_nonzero[resp_nonzero["segment"] == seg]
        vals = []
        for prod in ALL_PRODUCTS:
            low = sub[(sub["product"]==prod) & (sub["tier"]=="Low")]["resp_rate"].mean()
            high = sub[(sub["product"]==prod) & (sub["tier"]=="High")]["resp_rate"].mean()
            if pd.notna(low) and low > 0 and pd.notna(high):
                vals.append(float(np.clip(1.0 - (high / max(low,1e-6)), 0.0, 1.0)))
        sens_rows.append({"segment": seg, "learned_sensitivity": (np.mean(vals) if vals else np.nan)})
    sens_df = pd.DataFrame(sens_rows)

    st.dataframe(sens_df, use_container_width=True)
    st.caption("Heuristic: sensitivity ≈ average of 1 − (High/Low) response across products within each segment. Higher = more sensitive.")

    # -------- Optional: push learned sensitivity back to dashboard --------
    st.markdown("Use these learned sensitivities on the Dashboard?")
    if st.button("Apply learned sensitivities"):
        exp = st.session_state.experimenter = PriceExperimenter()
        for _, r in offers.iterrows():
            exp.record_outcome(r["segment"], r["product"], r["tier"], bool(r["took"]))
        learned_map = {}
        for seg in SEGMENTS:
            learned_map[seg] = exp.learned_sensitivity_for_segment(seg)
        st.session_state.learned_sensitivity_map = learned_map
        st.session_state.use_learned_sensitivity = True
        st.success("Applied learned sensitivities. Open the Dashboard to see them reflected and used by the engine.")

# ===== NEW: HOW TO USE (PLAIN ENGLISH) =====
with tab_plain:
    st.subheader("🧠 How to Use This Tool — Plain-English Guide")
    st.markdown("""
**What it does (in human terms)**
- Think of each customer as having **tastes** (deciles) and **budgets** (balance/tenure).  
- The tool looks at **what worked in the past** (history → baseline response), then **picks the best product + price** for each person
  by also considering **how price-sensitive** their segment is.
- We then **try those offers**, measure who actually accepts, and **learn real price sensitivity** to improve the next round.

**Your simple workflow**
1) **Pick products and prices** in the left sidebar (Low / Mid / High per product).
2) In **Dashboard**:
   - Set your **price-sensitivity sliders** (0 = won’t mind price, 1 = very price sensitive).
   - Compare **BAU vs Personalized** expected revenue by segment.
   - See which **products** contribute the most revenue.
3) In **Experiments**:
   - Generate a **simulated offer history** (like a campaign result) using Boost/Cap settings.
4) In **Agent 2**:
   - Inspect **response rates** by segment, product, tier.
   - Click **Apply learned sensitivities** to feed the next round.
5) In **Workflow / Lineage**:
   - See the **pipeline** and data **sources**.

**Tiny example**
- Suppose “Gamer” is very price sensitive. The engine will **prefer Low/Mid tiers** for them, boosting acceptance.  
- If a Gamer is more likely to take **SePP** than LOP (their deciles say so), the engine sets **SePP + Low/Mid** price.  
- Expected revenue = `price/12 × balance × tenure × probability`.  
- After offers go out, we measure who said “yes” and update how sensitive Gamers really are.

**What to tune**
- **Prices** (per product & tier)
- **Sensitivity sliders** (until you’ve learned them from offers)
- **Boost/Cap/Min-Yes** (to control the simulated campaign intensity)

**Outputs to watch**
- **Segment ER — BAU vs Personalized** (should go up with good pricing)
- **Personalized ER by Product** (which product is doing the heavy lifting)
- **Response Rates by Tier** (does Low really beat High for Gamers?)
""")
