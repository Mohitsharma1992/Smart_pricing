import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_selected_columns(df: pd.DataFrame, selected_cols: list):
    """Plot up to 3 selected columns in a single row. Chooses plot type by dtype."""
    n = len(selected_cols)
    cols = st.columns(n)
    for i, col in enumerate(selected_cols):
        with cols[i]:
            try:
                if pd.api.types.is_numeric_dtype(df[col]):
                    fig, axes = plt.subplots(2, 1, figsize=(4, 5), gridspec_kw={'height_ratios': [3, 1]})
                    sns.histplot(df[col].dropna(), ax=axes[0], kde=True, color='skyblue')
                    axes[0].set_title(f"Histogram: {col}")
                    sns.boxplot(x=df[col].dropna(), ax=axes[1], color='lightgreen')
                    axes[1].set_title(f"Boxplot: {col}")
                    plt.tight_layout()
                    st.pyplot(fig)
                elif pd.api.types.is_categorical_dtype(df[col]) or df[col].dtype == object:
                    value_counts = df[col].value_counts().head(10)
                    fig, ax = plt.subplots(figsize=(3,3))
                    value_counts.plot.pie(autopct='%1.1f%%', ax=ax, ylabel='')
                    ax.set_title(f"Pie chart: {col}")
                    st.pyplot(fig)
                else:
                    value_counts = df[col].value_counts().head(10)
                    fig, ax = plt.subplots(figsize=(4,3))
                    value_counts.plot.bar(ax=ax, color='coral')
                    ax.set_title(f"Value counts: {col}")
                    st.pyplot(fig)
            except Exception as e:
                st.write(f"Could not plot {col}: {e}")
