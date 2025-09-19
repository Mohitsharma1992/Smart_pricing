Modular layout

The app was reorganized into a `src/` package for clarity:

- `src/app.py` - entrypoint and Streamlit shim (use `streamlit run app.py` at repo root)
- `src/ui.py` - Streamlit UI builder
- `src/visuals.py` - plotting helpers
- `src/agents/` - agentic pipeline modules

To run the Streamlit interface from the project root:

```powershell
& .venv\Scripts\python.exe -m streamlit run app.py
```
