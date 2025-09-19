import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Smart Pricing Dashboard", layout="wide")

st.title("Smart Pricing Simulation Dashboard")

# Load simulation outputs
data_path = Path("outputs/customer_offers_simulation.csv")
summary_path = Path("outputs/project_summary.csv")

if not data_path.exists() or not summary_path.exists():
    st.warning("Run the simulation script first to generate outputs.")
else:
    df = pd.read_csv(data_path)
    summary_df = pd.read_csv(summary_path)

    st.header("Summary")
    st.dataframe(summary_df, use_container_width=True)

    st.header("Customer Offers Simulation")
    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Uptake by Segment")
    uptake = df.groupby("segment")["personal_accepted"].mean().reset_index()
    st.bar_chart(uptake.set_index("segment"))

    st.subheader("Revenue by Product")
    rev = df.groupby("personal_offered_product")["personal_revenue"].sum().reset_index()
    st.bar_chart(rev.set_index("personal_offered_product"))

    st.subheader("Churn Probability Distribution")
    st.histogram(df["personal_churn_prob"], bins=20)

    st.subheader("Price Distribution (Personalized)")
    st.histogram(df["personal_offered_price_guarded"], bins=20)

    st.markdown("---")
    st.caption("Data shown is from the most recent simulation run.")
