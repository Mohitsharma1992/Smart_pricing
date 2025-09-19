"""
Small entrypoint shim. The real modular app lives in `src.app`.

This file exists so existing Streamlit runs (`streamlit run app.py`) continue to work.
"""

from src.app import main

if __name__ == '__main__':
    main()

