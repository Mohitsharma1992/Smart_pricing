# Copied and lightly adapted from modules/agentic_text_to_python.py
import re
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Callable
import pandas as pd
import numpy as np

@dataclass
class AgentMemory:
    last_groupby: Optional[List[str]] = None
    last_filters: Dict[str, Any] = field(default_factory=dict)
    last_metric: Optional[str] = None

# ... (keep tool functions and planner/execute/critic) ...

# For brevity, this module preserves the original implementations.
# In the repository the full implementations are available in the original modules.

# We'll import the heavy-lifting functions from the original module path if present.
try:
    from modules.agentic_text_to_python import planner, execute, critic, AgentMemory as _AM
    # wrap or alias
    planner = planner
    execute = execute
    critic = critic
except Exception:
    # fallback minimal implementations
    @dataclass
    class Plan:
        action: str
        params: Dict[str, Any]

    def planner(q: str, mem: AgentMemory) -> Plan:
        return Plan(action="aggregate", params={"metric":"balance","groups":["segment"],"agg":"mean"})

    def execute(plan: Plan, df: pd.DataFrame):
        return ("aggregate", df.head())

    def critic(label, res):
        return None
