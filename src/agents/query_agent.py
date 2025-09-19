import streamlit as st
import pandas as pd
import numpy as np
import re
import sqlite3
from sqlalchemy import create_engine

# LangChain imports for SQL and Ollama
from langchain_community.utilities import SQLDatabase
from langchain_ollama import OllamaLLM
from langchain_community.agent_toolkits import create_sql_agent
from langchain.chains import create_sql_query_chain

def extract_sql_from_response(response):
    """Extract SQL code block from LLM response string."""
    # Look for SQL code block between triple backticks or after 'SQLResult:'
    sql_pattern = r"```(?:sql)?\n(.*?);?\n```"
    match = re.search(sql_pattern, response, re.DOTALL)
    if match:
        sql = match.group(1).strip()
        return sql
    # Fallback: look for first SELECT statement
    select_pattern = r"(SELECT[\s\S]+?;?)\n"
    match = re.search(select_pattern, response, re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip(';')
    return None

# This module wires the UI chat box to the agentic pipeline.
# For now the UI remains minimal: a text area and a button to run.

from src.agents.text_to_python import planner, execute, critic, AgentMemory
try:
    from modules.agentic_text_to_python import Plan
except ImportError:
    from dataclasses import dataclass
    @dataclass
    class Plan:
        action: str
        params: dict

# Import resolver from canonical modules implementation for robustness
try:
    from modules.agentic_text_to_python import resolve_metric
except Exception:
    # fallback: simple resolver using dataframe columns
    def resolve_metric(m: str, df: pd.DataFrame):
        if m in df.columns:
            return m
        low_map = {c.lower(): c for c in df.columns}
        return low_map.get(m.lower()) if isinstance(m, str) else None

# Ollama configuration - Using DeepSeek R1 for better reasoning
OLLAMA_MODEL = "deepseek-r1:8b"  # Better reasoning for SQL generation

# Create LangChain Ollama LLM instance
llm = OllamaLLM(model=OLLAMA_MODEL, temperature=0.0)

def query_ollama(prompt, model=OLLAMA_MODEL):
    """Query Ollama using LangChain LLM instance."""
    try:
        # Use LangChain Ollama instance instead of subprocess
        response = llm.invoke(prompt)
        yield response
    except Exception as e:
        yield f"❌ Ollama error: {e}"

def analyze_text_to_numbers(user_query: str, df: pd.DataFrame):
    """Use Ollama to analyze the user query and extract or infer numerical data."""
    schema_info = f"Data Schema: {dict(zip(df.columns, df.dtypes.astype(str)))}. Sample rows: {df.head(3).to_string()}. Total rows: {len(df)}."
    prompt = f"""
    Analyze the following user query and extract any numerical information or infer numbers from the text.
    Query: "{user_query}"
    Data Context: {schema_info}
    Provide a brief summary of any numbers mentioned or implied, in a structured format. Keep it short and concise.
    """
    return query_ollama(prompt)

def explain_output_in_english(result_label: str, result_df: pd.DataFrame):
    """Use Ollama to explain the output DataFrame in plain English."""
    if isinstance(result_df, pd.DataFrame):
        summary = result_df.describe().to_string()
        prompt = f"""
        Explain the following data analysis result in simple English.
        Label: {result_label}
        Data Summary: {summary}
        Provide a clear, concise explanation of what this result means. Keep it short.
        """
    else:
        prompt = f"""
        Explain the following result in simple English.
        Label: {result_label}
        Result: {result_df}
        Keep the explanation brief.
        """
    return query_ollama(prompt)

def generate_plan_with_ollama(user_query: str, df: pd.DataFrame) -> str:
    """Use Ollama to generate a better plan for the query."""
    columns = df.columns.tolist()
    schema_info = f"Data Schema: {dict(zip(df.columns, df.dtypes.astype(str)))}. Sample rows: {df.head(3).to_string()}. Total rows: {len(df)}."
    prompt = f"""
    Given the user query: "{user_query}"
    And the available columns: {columns}
    Data Context: {schema_info}
    Generate a plan to analyze the data. Suggest what operation to perform (e.g., aggregate, filter, topk) and the parameters.
    Output in JSON format: {{"action": "aggregate", "params": {{"metric": "column", "groups": ["column"], "agg": "mean"}}}}
    Keep the plan concise.
    """
    response = ""
    for partial in query_ollama(prompt):
        response = partial
    return response

import sqlite3

def create_simplified_schema(df: pd.DataFrame) -> str:
    """Create a simplified, grouped schema for better LLM understanding."""
    groups = {
        "Customer Info": ["customer_id"],
        "Payments": [col for col in df.columns if "Payment" in col and "Month" in col],
        "Payment Aggregates": [col for col in df.columns if "Payment" in col and "Month" not in col],
        "Spending": [col for col in df.columns if "Spend" in col and "Month" in col],
        "Spend Aggregates": [col for col in df.columns if "Spend" in col and "Month" not in col],
        "Credit Limits": [col for col in df.columns if "CreditLimit" in col],
        "Utilization": [col for col in df.columns if "Utilisation" in col],
        "Balance Transfers": [col for col in df.columns if "BT" in col],
        "Model Scores": [col for col in df.columns if "Decile" in col or "Model" in col]
    }

    schema_parts = []
    for group_name, columns in groups.items():
        if columns:
            schema_parts.append(f"{group_name}: {', '.join(columns[:5])}{'...' if len(columns) > 5 else ''}")

    return " | ".join(schema_parts)

def generate_sql_query(user_query: str, df: pd.DataFrame) -> str:
    """Use Ollama to generate SQL query with improved prompting."""
    # Try simple pattern matching first for common queries
    user_query_lower = user_query.lower()

    # Count queries
    if any(word in user_query_lower for word in ["count", "how many", "number of", "total number"]):
        return "SELECT COUNT(*) FROM data_table;"

    # Average queries
    elif any(word in user_query_lower for word in ["average", "avg", "mean"]):
        if "balance" in user_query_lower:
            return "SELECT AVG(BT_Balance_Month_6) FROM data_table;"
        elif "payment" in user_query_lower:
            return "SELECT AVG(Payment_6m_Total) FROM data_table;"
        elif "spend" in user_query_lower:
            return "SELECT AVG(Spend_6m_Total) FROM data_table;"
        else:
            return "SELECT AVG(Payment_6m_Total) FROM data_table;"

    # Sum/total queries
    elif any(word in user_query_lower for word in ["total", "sum", "total sum"]):
        if "payment" in user_query_lower:
            return "SELECT SUM(Payment_6m_Total) FROM data_table;"
        elif "spend" in user_query_lower:
            return "SELECT SUM(Spend_6m_Total) FROM data_table;"
        else:
            return "SELECT SUM(Payment_6m_Total) FROM data_table;"

    # Use simplified schema for better understanding
    simplified_schema = create_simplified_schema(df)

    # Improved prompt optimized for DeepSeek R1 reasoning
    prompt = f"""You are an expert SQL analyst. Think step by step to generate the correct SQLite query.

User Question: "{user_query}"

Available Data Groups: {simplified_schema}

Reasoning Process:
1. Understand what the user is asking for
2. Identify which data group(s) contain the relevant information
3. Determine the appropriate SQL operation (COUNT, AVG, SUM, SELECT, etc.)
4. Choose the correct column names from the available groups
5. Construct a valid SQLite query

Examples:
- Question: "How many customers?" → SELECT COUNT(*) FROM data_table
- Question: "Average payment amount?" → SELECT AVG(Payment_6m_Total) FROM data_table
- Question: "Total spending?" → SELECT SUM(Spend_6m_Total) FROM data_table

Output only the final SQL query, no explanation or reasoning steps."""

    response = ""
    try:
        for partial in query_ollama(prompt):
            response = partial
        sql = response.strip()

        # Clean up common LLM artifacts
        sql = sql.replace("```sql", "").replace("```", "").strip()

        # Basic validation
        if sql and any(keyword in sql.lower() for keyword in ["select", "insert", "update", "delete"]):
            return sql
        else:
            # Try with a much simpler prompt
            simple_prompt = f"Convert this question to SQL: {user_query}. Use table 'data_table'."
            simple_response = ""
            for partial in query_ollama(simple_prompt):
                simple_response = partial
            simple_sql = simple_response.strip().replace("```sql", "").replace("```", "").strip()

            if simple_sql and any(keyword in simple_sql.lower() for keyword in ["select", "insert", "update", "delete"]):
                return simple_sql
            else:
                return "SELECT * FROM data_table LIMIT 10;"
    except Exception as e:
        return "SELECT * FROM data_table LIMIT 10;"

def execute_sql_query(conn: sqlite3.Connection, sql_query: str) -> pd.DataFrame:
    """Execute the SQL query and return results as DataFrame."""
    try:
        result_df = pd.read_sql_query(sql_query, conn)
        return result_df
    except Exception as e:
        return pd.DataFrame({"Error": [str(e)]})

def summarize_result_in_3_lines(result_df: pd.DataFrame, user_query: str) -> str:
    """Use Ollama to summarize the result in exactly 3 lines."""
    if result_df.empty or "Error" in result_df.columns:
        return "No valid results found."

    # Create a simple summary for small models
    num_rows = len(result_df)
    num_cols = len(result_df.columns)

    if num_rows == 1:
        # Single result
        values = result_df.iloc[0].to_dict()
        summary = f"Found 1 result: {values}"
    else:
        # Multiple results - show aggregates
        if result_df.select_dtypes(include=[np.number]).shape[1] > 0:
            numeric_cols = result_df.select_dtypes(include=[np.number]).columns
            means = result_df[numeric_cols].mean()
            summary = f"Found {num_rows} results. Averages: {dict(means.head(3))}"
        else:
            summary = f"Found {num_rows} results with {num_cols} columns."

    # Try LLM summary if result is simple
    if num_rows <= 5:
        result_str = result_df.head(3).to_string(index=False)
        prompt = f"""Analyze this query result and provide a concise 2-3 line summary.

Query: "{user_query}"
Results: {result_str}

Think about:
- What does this data represent?
- Are there any notable patterns or insights?
- What would be most useful to know about these results?

Provide a clear, concise summary in 2-3 lines."""
        try:
            for partial in query_ollama(prompt):
                llm_summary = partial
            if llm_summary and len(llm_summary) > 10:
                return llm_summary.strip()
        except:
            pass

    return summary

def plan_to_sql(plan: Plan, df: pd.DataFrame) -> str:
    """Convert a Plan object to SQL query."""
    if plan.action == "aggregate":
        metric = plan.params.get("metric")
        groups = plan.params.get("groups", [])
        agg = plan.params.get("agg", "mean")
        
        # Resolve metric name
        resolved_metric = resolve_metric(metric, df)
        if not resolved_metric:
            raise ValueError(f"Could not resolve metric: {metric}")
        
        # Build SQL query
        if groups:
            group_cols = ", ".join(f'"{g}"' for g in groups if g in df.columns)
            if group_cols:
                sql = f"SELECT {group_cols}, {agg.upper()}({resolved_metric}) as {agg}_{resolved_metric} FROM data_table GROUP BY {group_cols}"
            else:
                sql = f"SELECT {agg.upper()}({resolved_metric}) as {agg}_{resolved_metric} FROM data_table"
        else:
            sql = f"SELECT {agg.upper()}({resolved_metric}) as {agg}_{resolved_metric} FROM data_table"
        
        return sql
    
    elif plan.action == "filter":
        # For filter, we'd need to build WHERE clause from conditions
        # For now, fall back to simple query
        return "SELECT * FROM data_table LIMIT 100"
    
    elif plan.action == "topk":
        by = plan.params.get("by")
        k = plan.params.get("k", 5)
        resolved_by = resolve_metric(by, df)
        if not resolved_by:
            raise ValueError(f"Could not resolve column: {by}")
        sql = f"SELECT * FROM data_table ORDER BY {resolved_by} DESC LIMIT {k}"
        return sql
    
    else:
        # Fallback
        return "SELECT * FROM data_table LIMIT 10"

def create_sql_database_from_df(df: pd.DataFrame, db_path: str = None) -> SQLDatabase:
    """Create a SQLDatabase from a pandas DataFrame using SQLite."""
    if db_path is None:
        # Use a temporary in-memory database if no path provided
        db_path = "sqlite:///:memory:"
    else:
        db_path = f"sqlite:///{db_path}"

    engine = create_engine(db_path)

    # Create table from DataFrame
    table_name = "data_table"
    df.to_sql(table_name, engine, index=False, if_exists='replace')

    # Create SQLDatabase instance
    db = SQLDatabase(engine=engine)
    return db

def create_sql_agent_from_db(db: SQLDatabase):
    """Create a SQL agent using the LangChain SQL agent."""
    agent_executor = create_sql_agent(
        llm,
        db=db,
        agent_type="zero-shot-react-description",
        verbose=True
    )
    return agent_executor

def create_sql_query_chain_from_db(db: SQLDatabase):
    """Create a SQL query chain using LangChain."""
    chain = create_sql_query_chain(llm, db)
    return chain

mem = AgentMemory()

def chat_query_ui(df: pd.DataFrame, conn: sqlite3.Connection):
    user_query = st.text_area("Your question:", key="chat_query_text_area")
    if st.button("Ask me (code)"):
        if not user_query:
            st.info("Type a question first.")
            return
        
        # Check cache first
        if 'query_cache' not in st.session_state:
            st.session_state['query_cache'] = {}
        cache_key = user_query.lower().strip()
        if cache_key in st.session_state['query_cache']:
            cached_result = st.session_state['query_cache'][cache_key]
            st.success("Using cached result!")
            st.subheader("Query Result")
            st.dataframe(cached_result['result'])
            st.subheader("Summary (3 lines)")
            st.write(cached_result['summary'])
            return
        
        st.write("Processing with LangChain SQL agent...")

        # Create SQL database from DataFrame
        db = create_sql_database_from_df(df)

        # Use LangChain SQL agent for query processing
        st.write("Creating SQL agent...")
        agent_executor = create_sql_agent_from_db(db)

        # Create a focused prompt for the agent
        agent_prompt = f"""
        First, write the SQL query from the table name data_table.
        Then answer: {user_query}
        Keep the response concise and only include the SQL query and result.
        """

        st.write("Running SQL agent...")
        try:
            agent_response = agent_executor.invoke({"input": agent_prompt})
            st.write("Agent Response:", agent_response)

            # Extract SQL from response if needed
            sql_query = extract_sql_from_response(str(agent_response))
            if sql_query:
                st.write("Extracted SQL:", sql_query)
                result = db.run(sql_query)
                st.subheader("Query Result")
                # Convert result to DataFrame for display
                if isinstance(result, str):
                    # Try to parse as CSV-like output
                    import io
                    result_df = pd.read_csv(io.StringIO(result), sep='|')
                    st.dataframe(result_df)
                else:
                    st.write(result)
            else:
                st.write("Could not extract SQL from agent response")

        except Exception as e:
            st.error(f"Agent error: {e}")
