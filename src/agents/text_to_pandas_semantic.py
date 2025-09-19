# Light wrapper copied from modules/text_to_pandas_semantic.py
try:
    from modules.text_to_pandas_semantic import nl_query, ALIAS
except Exception:
    def nl_query(q, df, alias_map=None):
        # trivial fallback: return df
        return df
    ALIAS = {}
