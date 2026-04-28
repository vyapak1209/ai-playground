from state import AgentState
from dspy_modules import configure_dspy, Router

LIST_OF_MODES = ["direct", "orchestrated"]


def decision_maker(state: AgentState) -> AgentState:
    """
    Analyzes the user message and decides which mode to use.
    Uses DSPy for structured, optimizable routing.
    """
    
    configure_dspy()
    router = Router()
    
    result = router(message=state["message"])
    
    mode = result["mode"]
    if mode not in LIST_OF_MODES:
        mode = "direct"
    
    return {"mode": mode}
