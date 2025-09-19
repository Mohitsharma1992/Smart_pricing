
import streamlit as st
import pandas as pd
import subprocess
import ast
# Import agentic planner and executor tools
from modules.agentic_text_to_python import planner, execute, critic, AgentMemory

# --- AGENTIC QUERY PIPELINE ---
# Each agent is responsible for a single task in the pipeline:
# 1. SemanticAgent: Applies semantic filtering to the DataFrame using nl_query.
# 2. PromptAgent: Builds a detailed prompt for the LLM, including schema, semantic info, and user query.
# 3. LLMCodeAgent: Calls the LLM to generate pandas code from the prompt.
# 4. ExecAgent: Executes the generated code safely and returns output/errors.
# 5. ErrorAgent: Handles and formats errors for user feedback.

from modules.text_to_pandas_semantic import nl_query, ALIAS

# --- AGENT 1: SemanticAgent ---
class SemanticAgent:
    """Applies semantic filtering to the DataFrame using nl_query and ALIAS."""
    def __init__(self, alias_map):
        self.alias_map = alias_map
    def filter(self, query, df):
        try:
            filtered = nl_query(query, df, self.alias_map)
            if isinstance(filtered, pd.DataFrame):
                return filtered
            return df
        except Exception as e:
            return df

# --- AGENT 2: PromptAgent ---
class PromptAgent:
    """Builds a prompt for the LLM using schema, semantic info, and user query."""
    def __init__(self, alias_map):
        self.alias_map = alias_map
    def build_prompt(self, df, user_query):
        schema_str = "\n".join([f"{col}: {dtype}" for col, dtype in zip(df.columns, df.dtypes)])
        semantic_info = pd.DataFrame({
            'Type': df.dtypes.astype(str),
            'Example Value': df.apply(lambda x: x.dropna().iloc[0] if x.dropna().shape[0] > 0 else '', axis=0),
            'Aliases': [", ".join([k for k, v in self.alias_map.items() if v == col]) for col in df.columns]
        })
        semantic_str = semantic_info.to_string()
        prompt = (
            f"You are a Python data and code assistant. Here is the schema of the user’s pandas DataFrame (column names and types):\n{schema_str}\n\n"
            f"Here is a semantic model of the DataFrame (column, type, example value, aliases):\n{semantic_str}\n\n"
            f"Question: {user_query}\n"
            "Write valid pandas code that answers the user’s question. You may use assignment, define functions, or use any pandas operation as needed. Output only the code, nothing else. Assume the DataFrame is named df."
        )
        return prompt

# --- AGENT 3: LLMCodeAgent ---
class LLMCodeAgent:
    """Calls the LLM to generate pandas code from the prompt."""
    def __init__(self, model, ollama_path):
        self.model = model
        self.ollama_path = ollama_path
    def generate_code(self, prompt):
        try:
            result = subprocess.run(
                [self.ollama_path, "run", self.model],
                input=prompt,
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()
        except Exception as e:
            return f"# LLM error: {e}"

# --- AGENT 4: ExecAgent ---
class ExecAgent:
    """Executes generated code safely and returns output/errors."""
    def execute(self, code, df):
        output = None
        error = None
        try:
            local_vars = {"df": df.copy(), "pd": pd}
            exec(code, {}, local_vars)
            if "df" in local_vars:
                df_out = local_vars["df"]
            else:
                df_out = df
            if "result" in local_vars:
                output = local_vars["result"]
            elif "output" in local_vars:
                output = local_vars["output"]
            return df_out, output, None, code
        except SyntaxError as e:
            error = f"SyntaxError: {e}\nRaw code returned:\n{code}"
        except Exception as e:
            error = f"{e}\nRaw code returned:\n{code}"
        return df, None, error, code

# --- AGENT 5: ErrorAgent ---
class ErrorAgent:
    """Handles and formats errors for user feedback."""
    def format_error(self, error):
        return f"Error executing code: {error}"

OLLAMA_MODEL = "gemma3:1b"
OLLAMA_PATH = r"C:\\Users\\vinee\\AppData\\Local\\Programs\\Ollama\\ollama.exe"

def query_ollama(prompt, model=OLLAMA_MODEL):
    try:
        result = subprocess.run(
            [OLLAMA_PATH, "run", model],
            input=prompt,
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout.strip()
    except Exception as e:
        return (
            "❌ <b>Ollama could not process your query.</b> "
            "<br>Please check that Ollama is running and the model is available. "
            "If the error persists, try a shorter or simpler question."
        )

# --- MAIN STREAMLIT UI: chat_query_ui ---
def chat_query_ui(df):
    """
    Main Streamlit UI for agentic query pipeline.
    Each agent is called in sequence, with comments explaining their role.
    """
    # Only show user query input and Ask me (code) button
    user_query = st.text_area("Your question:", key="chat_query_text_area")
    if st.button("Ask me (code)"):
        pass
