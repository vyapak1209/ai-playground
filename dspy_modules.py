"""
DSPy modules for structured LLM interactions.
These provide typed, optimizable prompts for the agent.
"""

import os
import dspy


def configure_dspy():
    """Configure DSPy with Anthropic."""
    lm = dspy.LM(
        "anthropic/claude-haiku-4-5-20251001",
        api_key=os.getenv("ANTHROPIC_API_KEY")
    )
    dspy.configure(lm=lm)


# ============================================================
# Signatures - Define typed inputs/outputs
# ============================================================

class RouteDecision(dspy.Signature):
    """Decide which mode to route user request to."""
    
    message: str = dspy.InputField(desc="The user's message")
    reasoning: str = dspy.OutputField(desc="Brief reasoning for the decision")
    mode: str = dspy.OutputField(desc="Either 'direct' or 'orchestrated'")


class NeedsQuestions(dspy.Signature):
    """Determine if clarifying questions are needed before responding."""
    
    user_request: str = dspy.InputField(desc="The user's request")
    needs_questions: bool = dspy.OutputField(desc="True if questions needed, False otherwise")
    questions: list[str] = dspy.OutputField(desc="List of clarifying questions (empty if not needed)")


class AnswerWithContext(dspy.Signature):
    """Generate a response using gathered context."""
    
    original_request: str = dspy.InputField(desc="The user's original request")
    context: str = dspy.InputField(desc="Q&A context gathered from user")
    response: str = dspy.OutputField(desc="Helpful response addressing the request")


class DirectResponse(dspy.Signature):
    """Generate a direct response to a user message."""
    
    message: str = dspy.InputField(desc="The user's message")
    history: str = dspy.InputField(desc="Conversation history (may be empty)")
    response: str = dspy.OutputField(desc="Helpful response")


class RequiresUserInput(dspy.Signature):
    """Determine if a task requires gathering information from the user before it can be completed."""
    
    task: str = dspy.InputField(desc="The task to analyze")
    requires_input: bool = dspy.OutputField(desc="True if the task explicitly asks to gather info FROM the user (ask questions, get preferences, understand their situation)")
    questions: list[str] = dspy.OutputField(desc="Questions to ask the user (empty if requires_input is False)")


class TaskPlan(dspy.Signature):
    """Break down a complex task into sub-tasks."""
    
    task: str = dspy.InputField(desc="The complex task to break down")
    subtasks: list[str] = dspy.OutputField(desc="List of atomic sub-tasks")


class TaskExecution(dspy.Signature):
    """Execute a single sub-task."""
    
    task: str = dspy.InputField(desc="The task to complete")
    result: str = dspy.OutputField(desc="Result of completing the task")


class SynthesizeResults(dspy.Signature):
    """Combine sub-task results into a final answer."""
    
    original_request: str = dspy.InputField(desc="The user's original request")
    results: str = dspy.InputField(desc="Results from all sub-tasks")
    final_answer: str = dspy.OutputField(desc="Comprehensive final response")


# ============================================================
# Modules - Composable reasoning patterns
# ============================================================

class Router(dspy.Module):
    """Routes requests to appropriate handlers."""
    
    def __init__(self):
        self.decide = dspy.ChainOfThought(RouteDecision)
    
    def forward(self, message: str) -> dict:
        result = self.decide(message=message)
        mode = result.mode.lower().strip()
        if mode not in ("direct", "orchestrated"):
            mode = "direct"
        return {"mode": mode, "reasoning": result.reasoning}


class QuestionAnalyzer(dspy.Module):
    """Analyzes if clarifying questions are needed."""
    
    def __init__(self):
        self.analyze = dspy.ChainOfThought(NeedsQuestions)
    
    def forward(self, user_request: str) -> dict:
        result = self.analyze(user_request=user_request)
        return {
            "needs_questions": result.needs_questions,
            "questions": result.questions if result.needs_questions else []
        }


class DirectResponder(dspy.Module):
    """Generates direct responses, optionally with context."""
    
    def __init__(self):
        self.respond = dspy.ChainOfThought(DirectResponse)
        self.respond_with_context = dspy.ChainOfThought(AnswerWithContext)
    
    def forward(self, message: str, history: str = "", context: str = None) -> str:
        if context:
            result = self.respond_with_context(
                original_request=message,
                context=context
            )
            return result.response
        else:
            result = self.respond(message=message, history=history)
            return result.response


class UserInputAnalyzer(dspy.Module):
    """Analyzes if a task requires gathering input from the user."""
    
    def __init__(self):
        self.analyze = dspy.ChainOfThought(RequiresUserInput)
    
    def forward(self, task: str) -> dict:
        result = self.analyze(task=task)
        return {
            "requires_input": result.requires_input,
            "questions": result.questions if result.requires_input else []
        }


class TaskOrchestrator(dspy.Module):
    """Plans and executes complex tasks."""
    
    def __init__(self):
        self.planner = dspy.ChainOfThought(TaskPlan)
        self.executor = dspy.ChainOfThought(TaskExecution)
        self.synthesizer = dspy.ChainOfThought(SynthesizeResults)
    
    def forward(self, task: str, user_context: str = None) -> dict:
        # Plan
        plan = self.planner(task=task)
        subtasks = plan.subtasks
        
        # Execute each subtask
        results = []
        for subtask in subtasks:
            # If we have user context, include it in execution
            if user_context:
                subtask_with_context = f"{subtask}\n\nUser provided context:\n{user_context}"
                result = self.executor(task=subtask_with_context)
            else:
                result = self.executor(task=subtask)
            results.append({"task": subtask, "result": result.result})
        
        # Synthesize
        results_text = "\n\n".join([
            f"Task: {r['task']}\nResult: {r['result']}" 
            for r in results
        ])
        final = self.synthesizer(original_request=task, results=results_text)
        
        return {
            "plan": subtasks,
            "results": results,
            "final_answer": final.final_answer
        }
