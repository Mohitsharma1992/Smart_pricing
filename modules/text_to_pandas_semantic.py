
import re
import pandas as pd

def build_alias_map(semantic_columns):
    alias = {}
    for canon, names in semantic_columns.items():
        alias[canon.lower()] = canon
        for n in names:
            alias[n.lower()] = canon
    return alias

def canon_col(token, alias_map):
    return alias_map.get(token.strip().lower())

def nl_query(text, df, alias_map):
    ql = text.lower()
    temp_df = df.copy()

    # BT holder filters
    if re.search(r"\b(bt holders?|has bt|with bt)\b", ql):
        temp_df = temp_df[temp_df["BT_Holder_Flag"] == True]
    if re.search(r"\bwithout bt|no bt\b", ql):
        temp_df = temp_df[temp_df["BT_Holder_Flag"] == False]

    # Trend filters
    trend_map = {
        "payments": "Payment_Trend",
        "payment": "Payment_Trend",
        "spend": "Spend_Trend",
        "utilisation": "Utilisation_Trend",
        "utilization": "Utilisation_Trend",
        "limit": "CreditLimit_Trend",
        "credit limit": "CreditLimit_Trend",
        "bt": "BT_Balance_Trend",
        "bt balance": "BT_Balance_Trend",
    }
    for kw, col in trend_map.items():
        if re.search(rf"(rising|increasing|up|positive)\s+{kw}", ql) or re.search(rf"{kw}\s+(rising|increasing|up|positive)", ql):
            temp_df = temp_df[temp_df[col] > 0]
        if re.search(rf"(falling|decreasing|down|negative)\s+{kw}", ql) or re.search(rf"{kw}\s+(falling|decreasing|down|negative)", ql):
            temp_df = temp_df[temp_df[col] < 0]

    # Decile filters
    for model, col in [("tepp","TEPP_Model_Decile"), ("sepp","SEPP_Model_Decile"), ("lop","LOP_Model_Decile")]:
        m = re.search(rf"{model}\s*(?:model\s*)?decile\s*(\d+)\s*[-–to]+\s*(\d+)", ql)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            temp_df = (temp_df[(temp_df[col] >= lo) & (temp_df[col] <= hi)])
        m2 = re.search(rf"{model}\s*(?:model\s*)?decile\s*(>=|>|<=|<|=)\s*(\d+)", ql)
        if m2:
            op, val = m2.group(1), int(m2.group(2))
            if op == ">=": temp_df = temp_df[temp_df[col] >= val]
            elif op == ">": temp_df = temp_df[temp_df[col] > val]
            elif op == "<=": temp_df = temp_df[temp_df[col] <= val]
            elif op == "<": temp_df = temp_df[temp_df[col] < val]
            elif op == "=": temp_df = temp_df[temp_df[col] == val]
        m3 = re.search(rf"{model}\s*(?:model\s*)?decile\s*(\d+)\+", ql)
        if m3:
            val = int(m3.group(1))
            temp_df = temp_df[temp_df[col] >= val]

    # Group-by patterns
    agg_alias = {
        "avg":"mean","average":"mean","mean":"mean",
        "sum":"sum","total":"sum",
        "count":"count","cnt":"count","number":"count","n":"count",
        "median":"median","min":"min","max":"max"
    }
    gb = re.search(r"(average|avg|mean|sum|count|median|min|max)\s+([a-zA-Z_ ]+?)\s+by\s+([a-zA-Z_ ]+)", ql)
    if gb:
        agg_word, measure_txt, by_txt = gb.groups()
        measure_col = canon_col(measure_txt, alias_map) or measure_txt.replace(" ", "_").title().replace(" ", "_")
        by_col = canon_col(by_txt, alias_map) or by_txt.replace(" ", "_").title().replace(" ", "_")
        if measure_col in temp_df.columns and by_col in temp_df.columns:
            fn = agg_alias.get(agg_word, "mean")
            res = (temp_df.groupby(by_col, dropna=False)[measure_col].agg(fn)
                   .reset_index().sort_values(by_col))
            return res

    # Count fallback
    if re.search(r"\bcount\b|\bhow many\b", ql):
        return pd.DataFrame({"count":[len(temp_df)]})

    # Order / Top N
    top = re.search(r"top\s+(\d+)\s+(?:by\s+)?([a-zA-Z_ ]+)?", ql)
    order_col = None
    topn = None
    if top:
        topn = int(top.group(1))
        cand = (top.group(2) or "").strip()
        if cand:
            cc = canon_col(cand, alias_map) or cand.replace(" ", "_").title().replace(" ", "_")
            if cc in temp_df.columns:
                order_col = cc

    if order_col is None:
        if "tepp" in ql: order_col = "TEPP_Model_Decile"
        elif "sepp" in ql: order_col = "SEPP_Model_Decile"
        elif "lop" in ql: order_col = "LOP_Model_Decile"
        elif "utilisation trend" in ql or "utilization trend" in ql: order_col = "Utilisation_Trend"
        elif "payment trend" in ql: order_col = "Payment_Trend"
        elif "spend trend" in ql: order_col = "Spend_Trend"

    if order_col and order_col in temp_df.columns:
        temp_df = temp_df.sort_values(order_col, ascending=False)

    want_cols = {"customer_id"}
    for key, canon in [
        ("tepp", "TEPP_Model_Decile"),
        ("sepp", "SEPP_Model_Decile"),
        ("lop", "LOP_Model_Decile"),
        ("bt trend", "BT_Balance_Trend"),
        ("payment trend", "Payment_Trend"),
        ("spend trend", "Spend_Trend"),
        ("utilisation trend", "Utilisation_Trend"),
        ("utilization trend", "Utilisation_Trend"),
        ("payments last 6 months", "Payment_6m_Total"),
        ("spend last 6 months", "Spend_6m_Total"),
        ("avg utilisation", "Utilisation_6m_Avg"),
        ("average credit limit", "CreditLimit_6m_Avg"),
    ]:
        if key in ql and canon in temp_df.columns:
            want_cols.add(canon)

    if want_cols == {"customer_id"}:
        for c in ["TEPP_Model_Decile","SEPP_Model_Decile","LOP_Model_Decile",
                  "Utilisation_Trend","Payment_Trend","Spend_Trend","BT_Holder_Flag"]:
            if c in temp_df.columns:
                want_cols.add(c)

    cols = [c for c in temp_df.columns if c in want_cols]
    res = temp_df[cols].head(topn or 20).reset_index(drop=True)
    return res

SEMANTIC = {
    "columns": {
        "customer_id": ["id","customer","cust id","client","account"],
        "Payment_6m_Total": ["payments last 6 months","total payments 6m","payment total 6m","total payments"],
        "Payment_Trend": ["payment trend","trend payments","rising/falling payments","payment slope"],
        "Spend_6m_Total": ["spend last 6 months","total spend 6m","spend total"],
        "Spend_Trend": ["spend trend","trend spend","spend slope"],
        "CreditLimit_6m_Avg": ["avg credit limit","average credit limit 6m","avg limit"],
        "CreditLimit_Trend": ["limit trend","trend credit limit","credit limit slope"],
        "Utilisation_6m_Avg": ["avg utilisation","average utilization 6m","util avg"],
        "Utilisation_Trend": ["utilisation trend","utilization trend","util trend"],
        "BT_Balance_Trend": ["bt balance trend","bt trend"],
        "BT_Holder_Flag": ["bt holder","has bt","balance transfer holder"],
        "SEPP_Model_Decile": ["sepp decile","sepp score"],
        "LOP_Model_Decile": ["lop decile","lop score"],
        "TEPP_Model_Decile": ["tepp decile","tepp score"],
    }
}
ALIAS = build_alias_map(SEMANTIC["columns"])
