import streamlit as st
import pandas as pd
from src.agents.query_agent import chat_query_ui
from src.visuals import plot_selected_columns


def build_ui():
    # Sidebar
    with st.sidebar:
        st.header("Instructions")
        st.write("""
        1. The default unsecured lending data is loaded.
        2. Use the chat to ask questions about the data.
        3. Explore summaries and visualizations in the tabs.
        """)
        st.markdown("---")
        st.caption("Smart Pricing Tool v1.0 (modular)")

    st.markdown("""
    <h1 style='font-size:2.2rem; color:#2c3e50; margin-bottom:0;'>🧠 Smart Pricing Tool</h1>
    <p style='font-size:1.1rem; color:#555; margin-top:0;'>This tool analyzes the default unsecured lending data. Use the chat to query insights interactively.</p>
    """, unsafe_allow_html=True)

    # Load default CSV and create SQL database (cached)
    if 'conn' not in st.session_state:
        default_csv_path = "data/unsecured_lending_dummy_1000_readable_with_deciles.csv"
        try:
            # Load CSV and fix data types for Arrow compatibility
            df = pd.read_csv(default_csv_path, encoding='utf-8')

            # Convert problematic columns to compatible types
            df['customer_id'] = df['customer_id'].astype(str)
            df['BT_Holder_Flag'] = df['BT_Holder_Flag'].astype(bool)

            # Convert all numeric columns to float32 for Arrow compatibility
            numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
            df[numeric_cols] = df[numeric_cols].astype('float32')

            # Ensure all object columns are strings (no mixed types)
            object_cols = df.select_dtypes(include=['object']).columns
            for col in object_cols:
                df[col] = df[col].astype(str)

            # Reset index to ensure clean integer index
            df = df.reset_index(drop=True)

            st.session_state['df'] = df
            # Create SQL database
            import sqlite3
            conn = sqlite3.connect(":memory:")
            df.to_sql('data_table', conn, if_exists='replace', index=False)
            st.session_state['conn'] = conn
            # Cache schema info
            schema_info = f"Table: data_table, Columns: {dict(zip(df.columns, df.dtypes.astype(str)))}. Sample: {df.head(3).to_string()}"
            st.session_state['schema_info'] = schema_info
            st.success(f"Loaded and cached data from {default_csv_path}")
        except FileNotFoundError:
            st.error(f"Default data file not found: {default_csv_path}")
            return
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return

    df = st.session_state['df']
    conn = st.session_state['conn']
    # Ensure schema_info is available
    if 'schema_info' not in st.session_state:
        schema_info = f"Table: data_table, Columns: {dict(zip(df.columns, df.dtypes.astype(str)))}. Sample: {df.head(3).to_string()}"
        st.session_state['schema_info'] = schema_info
    else:
        schema_info = st.session_state['schema_info']

    if df is not None:
        tab1, tab2 = st.tabs(["Chat with me", "Summarise my data"])
        with tab1:
            chat_query_ui(df, conn)
        with tab2:
            st.subheader("Column Data Types")
            st.write(df.dtypes)
            st.subheader("Missing Values")
            st.write(df.isnull().sum())
            st.subheader("Descriptive Statistics")
            st.write(df.describe())

            st.markdown("---")
            st.markdown("### Visualize up to 3 variables")
            all_cols = df.columns.tolist()
            selected_cols = st.multiselect(
                "Select up to 3 columns to visualize:",
                all_cols,
                default=all_cols[:3],
                max_selections=3
            )
            if selected_cols:
                plot_selected_columns(df, selected_cols)
