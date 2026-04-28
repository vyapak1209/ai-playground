from langgraph.types import interrupt
from state import AgentState
from dspy_modules import configure_dspy, QuestionAnalyzer, DirectResponder


def direct_handler(state: AgentState) -> AgentState:
    """
    Handles direct conversations using DSPy modules.
    Can dynamically interrupt to ask clarifying questions if needed.
    """
    
    configure_dspy()
    
    analyzer = QuestionAnalyzer()
    responder = DirectResponder()
    
    # Step 1: Analyze if we need clarifying questions
    analysis = analyzer(user_request=state["message"])
    
    if analysis["needs_questions"] and analysis["questions"]:
        # INTERRUPT: Pause and wait for user to answer questions
        user_answers = interrupt({
            "type": "clarifying_questions",
            "message": "I have a few questions before I can help you:",
            "questions": analysis["questions"]
        })
        
        # Build context from Q&A
        qa_context = "\n".join([
            f"Q: {q}\nA: {a}"
            for q, a in zip(analysis["questions"], user_answers.get("answers", []))
        ])
        
        # Generate response with context
        response = responder(
            message=state["message"],
            context=qa_context
        )
    else:
        # No questions needed - respond directly
        history_text = ""
        for msg in state.get("history", []):
            role = msg.get("role", "")
            content = msg.get("content", "")
            history_text += f"{role}: {content}\n"
        
        response = responder(
            message=state["message"],
            history=history_text
        )
    
    # Update history
    updated_history = state.get("history", []).copy()
    updated_history.append({"role": "user", "content": state["message"]})
    updated_history.append({"role": "assistant", "content": response})
    
    return {
        "final_answer": response,
        "history": updated_history
    }
