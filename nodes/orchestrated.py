from langgraph.types import interrupt
from state import AgentState
from dspy_modules import configure_dspy, UserInputAnalyzer, TaskOrchestrator


def orchestrated_handler(state: AgentState) -> AgentState:
    """
    Handles complex tasks requiring planning and execution.
    Supports HITL when the task requires gathering information from the user.
    """
    
    configure_dspy()
    
    input_analyzer = UserInputAnalyzer()
    orchestrator = TaskOrchestrator()
    
    # Step 1: Check if we need to gather information from the user first
    analysis = input_analyzer(task=state["message"])
    
    user_context = None
    
    if analysis["requires_input"] and analysis["questions"]:
        # INTERRUPT: Pause and wait for user to answer questions
        user_answers = interrupt({
            "type": "information_gathering",
            "message": "I need some information from you before I can complete this task:",
            "questions": analysis["questions"]
        })
        
        # Build context from Q&A
        user_context = "\n".join([
            f"Q: {q}\nA: {a}"
            for q, a in zip(analysis["questions"], user_answers.get("answers", []))
        ])
    
    # Step 2: Plan, execute, and synthesize (with user context if gathered)
    result = orchestrator(task=state["message"], user_context=user_context)
    
    # Update history
    updated_history = state.get("history", []).copy()
    updated_history.append({"role": "user", "content": state["message"]})
    updated_history.append({"role": "assistant", "content": result["final_answer"]})
    
    return {
        "final_answer": result["final_answer"],
        "history": updated_history,
        "tool_results": result["results"]
    }
