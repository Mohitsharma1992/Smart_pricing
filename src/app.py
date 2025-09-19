import streamlit as st
from src.ui import build_ui

def main():
    st.set_page_config(page_title="Smart Pricing - Modular", layout="wide")
    build_ui()

if __name__ == '__main__':
    main()
