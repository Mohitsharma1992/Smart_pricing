# agentic_text_to_python.py
import re
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Callable
import pandas as pd
import numpy as np
import difflib

def demo_dataframe(n_customers: int = 1000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    segments = ["Prime", "Mass", "Value", "Youth"]
    products = ["CreditCard", "PersonalLoan", "InstallmentPlan"]
    df = pd.DataFrame({
        "customer_id": np.arange(1, n_customers + 1),
        "segment": rng.choice(segments, size=n_customers, p=[0.35, 0.4, 0.2, 0.05]),
        "product": rng.choice(products, size=n_customers, p=[0.55, 0.25, 0.20]),
        "balance": np.round(rng.gamma(3, 1200, size=n_customers), 2),
        "rate_apr": np.round(rng.normal(0.159, 0.03, size=n_customers).clip(0.06, 0.29), 4),
        "months_on_book": rng.integers(1, 72, size=n_customers),
        "responded": rng.choice([0, 1], size=n_customers, p=[0.78, 0.22]),
    })
    # compute dependent columns
    df["offer_apr"] = np.round(df["rate_apr"] - rng.uniform(0.0, 0.03, size=n_customers), 4)
    df["rev_month"] = np.round(df["balance"] * (df["rate_apr"] / 12), 2)
    return df

@dataclass
class AgentMemory:
    last_groupby: Optional[List[str]] = None
    last_filters: Dict[str, Any] = field(default_factory=dict)
    last_metric: Optional[str] = None

def tool_groupby_agg(
    df: pd.DataFrame,
    group_cols: List[str],
    metric: str,
    agg: str = "mean",
    topk: Optional[int] = None,
    ascending: bool = False,
) -> pd.DataFrame:
    if any(col not in df.columns for col in group_cols):
        raise ValueError(f"Unknown group columns: {group_cols}")
    if metric not in df.columns:
        raise ValueError(f"Unknown metric: {metric}")
    out = (
        df.groupby(group_cols, dropna=False)[metric]
        .agg(agg)
        .reset_index()
        .rename(columns={metric: f"{agg}_{metric}"})
    )
    if topk:
        out = out.sort_values(by=out.columns[-1], ascending=ascending).head(topk)
    return out

def tool_filter(
    df: pd.DataFrame,
    conditions: List[Tuple[str, str, Any]],
) -> pd.DataFrame:
    mask = pd.Series([True] * len(df))
    ops: Dict[str, Callable[[pd.Series, Any], pd.Series]] = {
        "==": lambda s, v: s == v,
        "!=": lambda s, v: s != v,
        ">": lambda s, v: s > v,
        "<": lambda s, v: s < v,
        ">=": lambda s, v: s >= v,
        "<=": lambda s, v: s <= v,
        "in": lambda s, v: s.isin(v if isinstance(v, list) else [v]),
    }
    for col, op, val in conditions:
        if col not in df.columns:
            raise ValueError(f"Unknown column in filter: {col}")
        if op not in ops:
            raise ValueError(f"Unsupported operator: {op}")
        mask &= ops[op](df[col], val)
    return df[mask].copy()

def tool_topk(
    df: pd.DataFrame,
    by: str,
    k: int = 5,
    ascending: bool = False
) -> pd.DataFrame:
    if by not in df.columns:
        raise ValueError(f"Unknown sort column: {by}")
    return df.sort_values(by=by, ascending=ascending).head(k).reset_index(drop=True)

def tool_simple_price_cut_effect(
    df: pd.DataFrame,
    cut_bps: float = 100.0,
    elas: float = -0.8
) -> pd.DataFrame:
    base = df.copy()
    base["apr_change"] = -(cut_bps / 10000.0)
    base["resp_pred"] = base["responded"]
    base["resp_rate_base"] = base["responded"]
    base["resp_rate_new"] = (base["resp_rate_base"] + (elas * base["apr_change"]))\
        .clip(0.0, 1.0)
    base["rate_new"] = (base["rate_apr"] + base["apr_change"]).clip(0.01, None)
    base["rev_month_new"] = np.round(base["balance"] * (base["rate_new"] / 12.0), 2)
    out = base.groupby("segment", dropna=False).agg(
        resp_rate_base=("resp_rate_base", "mean"),
        resp_rate_new=("resp_rate_new", "mean"),
        rev_month_base=("rev_month", "mean"),
        rev_month_new=("rev_month_new", "mean"),
    ).reset_index()
    out["resp_rate_lift_pp"] = np.round(100 * (out["resp_rate_new"] - out["resp_rate_base"]), 2)
    out["rev_month_delta"] = np.round(out["rev_month_new"] - out["rev_month_base"], 2)
    return out

AGG_WORDS = {
    "mean": ["average", "mean", "avg"],
    "sum": ["sum", "total", "revenue", "volume"],
    "count": ["count", "how many", "number of"],
    "median": ["median"],
    "max": ["max", "maximum", "highest"],
    "min": ["min", "minimum", "lowest"]
}
METRIC_MAP = {
    "balance": ["balance", "balances"],
    "rate_apr": ["apr", "rate", "interest rate"],
    "rev_month": ["revenue", "rev", "interest income", "monthly revenue"],
    "responded": ["response", "responded", "conversion"]
}
GROUP_MAP = {
    "segment": ["segment", "cohort", "tier"],
    "product": ["product", "card", "loan", "plan"]
}

def normalize_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def resolve_metric(m: str, df: pd.DataFrame) -> Optional[str]:
    """Try to resolve a logical metric name to an actual df column.

    Strategies:
    - exact match
    - case-insensitive match
    - substring match
    - fuzzy match using difflib
    Returns the matched column name or None.
    """
    if m is None:
        return None
    # 1. exact
    if m in df.columns:
        return m
    # 2. case-insensitive
    low_map = {c.lower(): c for c in df.columns}
    if m.lower() in low_map:
        return low_map[m.lower()]
    # 3. substring match
    for c in df.columns:
        if m.lower() in c.lower():
            return c
    # 4. fuzzy match
    candidates = difflib.get_close_matches(m, df.columns.tolist(), n=1, cutoff=0.6)
    if candidates:
        return candidates[0]
    return None

@dataclass
class Plan:
    action: str
    params: Dict[str, Any]

def match_metric(q: str) -> Optional[str]:
    for k, vs in METRIC_MAP.items():
        if any(w in q for w in vs):
            return k
    return None

def match_group(q: str) -> List[str]:
    groups = []
    for k, vs in GROUP_MAP.items():
        if any(w in q for w in vs):
            groups.append(k)
    return groups

def match_agg(q: str) -> str:
    for agg, vs in AGG_WORDS.items():
        if any(w in q for w in vs):
            return agg
    return "mean"

def parse_filters(q: str) -> List[Tuple[str, str, Any]]:
    conds: List[Tuple[str, str, Any]] = []
    m = re.search(r"segment\s*==?\s*([a-zA-Z]+)", q)
    if m:
        conds.append(("segment", "==", m.group(1).title()))
    m = re.search(r"product\s+in\s*\[([^\]]+)\]", q)
    if m:
        items = [x.strip().strip("'\"").title() for x in m.group(1).split(",")]
        conds.append(("product", "in", items))
    for col in ["balance", "rate_apr", "months_on_book", "rev_month"]:
        for op in [">=", "<=", ">", "<", "=="]:
            pattern = rf"{col}\s*{re.escape(op)}\s*([0-9]+\.?[0-9]*)"
            m = re.search(pattern, q)
            if m:
                val = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
                conds.append((col, op, val))
                break
    return conds

def planner(query: str, mem: AgentMemory, df: Optional[pd.DataFrame] = None) -> Plan:
    q = normalize_text(query)
    if "price cut" in q or "reduce apr" in q or "cut apr" in q or "bps" in q:
        m = re.search(r"(\d+)\s*bps", q)
        cut = float(m.group(1)) if m else 100.0
        return Plan(action="price_cut", params={"cut_bps": cut})
    if "top" in q:
        m = re.search(r"top\s*(\d+)", q)
        k = int(m.group(1)) if m else 5
        metric = match_metric(q) or "rev_month"
        return Plan(action="topk", params={"by": metric, "k": k})
    if any(w in q for w in ["where", "filter", "only", "segment =="]) or "product in" in q:
        return Plan(action="filter", params={"conditions": parse_filters(q)})
    metric = match_metric(q)
    # If no metric found in text, pick a sensible default from the dataframe if available
    if metric is None:
        # try to pick a metric from METRIC_MAP that exists in df
        if df is not None:
            for m in METRIC_MAP.keys():
                if m in df.columns:
                    metric = m
                    break
            # if still not found, pick first numeric column
            if metric is None:
                num_cols = df.select_dtypes(include=["number"]).columns.tolist()
                if num_cols:
                    metric = num_cols[0]
    if metric is None:
        metric = "balance"

    groups = match_group(q) or (mem.last_groupby or ["segment"])
    agg = match_agg(q)
    return Plan(action="aggregate", params={"metric": metric, "groups": groups, "agg": agg})

def execute(plan: Plan, df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
    if plan.action == "aggregate":
        # Be tolerant if planner suggested groups that don't exist in the dataframe.
        groups = plan.params.get("groups", []) or []
        # Keep only groups that are present in df
        present_groups = [g for g in groups if g in df.columns]
        metric = plan.params.get("metric")
        agg = plan.params.get("agg", "mean")

        def resolve_metric(m: str, df: pd.DataFrame) -> Optional[str]:
            """Try to resolve a logical metric name to an actual df column.

            Strategies:
            - exact match
            - case-insensitive match
            - substring match
            - fuzzy match using difflib
            """
            if m is None:
                return None
            # 1. exact
            if m in df.columns:
                return m
            # 2. case-insensitive
            low_map = {c.lower(): c for c in df.columns}
            if m.lower() in low_map:
                return low_map[m.lower()]
            # 3. substring match
            for c in df.columns:
                if m.lower() in c.lower():
                    return c
            # 4. fuzzy match
            candidates = difflib.get_close_matches(m, df.columns.tolist(), n=1, cutoff=0.6)
            if candidates:
                return candidates[0]
            return None

        resolved_metric = resolve_metric(metric, df)

        if present_groups:
            if resolved_metric is None:
                raise ValueError(f"Unknown metric: {metric}")
            res = tool_groupby_agg(df, present_groups, resolved_metric, agg)
            return (f"{agg} of {resolved_metric} by {', '.join(present_groups)}", res)
        else:
            # No valid group columns available. Fall back to aggregating the metric across the whole df.
            if resolved_metric is None:
                raise ValueError(f"Unknown metric: {metric}. Available columns: {', '.join(df.columns)}")
            # Compute aggregation on the metric column
            try:
                mcol = resolved_metric
                if agg == "mean":
                    val = float(df[mcol].dropna().mean())
                elif agg == "sum":
                    val = float(df[mcol].dropna().sum())
                elif agg == "median":
                    val = float(df[mcol].dropna().median())
                elif agg == "max":
                    val = float(df[mcol].dropna().max())
                elif agg == "min":
                    val = float(df[mcol].dropna().min())
                else:
                    val = float(df[mcol].dropna().agg(agg))
            except Exception:
                # If aggregation fails (e.g., non-numeric), return a value counts table instead
                vc = df[resolved_metric].value_counts().reset_index()
                vc.columns = [resolved_metric, "count"]
                return (f"value_counts_of_{resolved_metric}", vc)

            res = pd.DataFrame({f"{agg}_{resolved_metric}": [val]})
            return (f"{agg} of {resolved_metric} (no group)", res)
    elif plan.action == "filter":
        res = tool_filter(df, plan.params["conditions"])
        return ("filtered_rows", res)
    elif plan.action == "topk":
        res = tool_topk(df, by=plan.params["by"], k=plan.params["k"])
        return (f"top{plan.params['k']}_by_{plan.params['by']}", res)
    elif plan.action == "price_cut":
        res = tool_simple_price_cut_effect(df, cut_bps=plan.params["cut_bps"])
        return (f"price_cut_{int(plan.params['cut_bps'])}bps_effect", res)
    else:
        raise ValueError("Unknown plan action")

def critic(label: str, res: pd.DataFrame) -> Optional[str]:
    if res is None or (isinstance(res, pd.DataFrame) and res.empty):
        return "No rows returned. Consider relaxing filters or checking column names."
    if isinstance(res, pd.DataFrame) and len(res) > 100_000:
        return "Result is very large; consider grouping or selecting fewer columns."
    return None

def pretty(df: pd.DataFrame, max_rows: int = 10) -> str:
    if len(df) <= max_rows:
        return df.to_string(index=False)
    head = df.head(max_rows).to_string(index=False)
    return f"{head}\n... ({len(df)-max_rows} more rows)"

def main():
    df = demo_dataframe()
    mem = AgentMemory()
    print("Agentic Text→Python for Structured Data (demo)\n")
    print("Columns:", ", ".join(df.columns))
    print("\nTry e.g.:")
    examples = [
        "average balance by segment",
        "sum revenue by product",
        "top 5 customers by balance",
        "filter where segment == Prime and balance > 5000",
        "what if we do a 100 bps price cut",
        "reduce apr by 75 bps",
    ]
    for ex in examples:
        print(" -", ex)
    print("\nType 'exit' to quit.\n")
    while True:
        q = input("Q> ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        plan = planner(q, mem)
        try:
            label, result = execute(plan, df)
            warn = critic(label, result)
            print(f"\nPlan: {plan}\n")
            if isinstance(result, pd.DataFrame):
                print(pretty(result))
            else:
                print(result)
            if warn:
                print("\n[Critic]", warn)
            if plan.action == "aggregate":
                mem.last_groupby = plan.params["groups"]
                mem.last_metric  = plan.params["metric"]
            if plan.action == "filter":
                mem.last_filters = {c[0]: c[2] for c in plan.params["conditions"]}
        except Exception as e:
            print(f"[Error] {e}")

if __name__ == "__main__":
    main()
