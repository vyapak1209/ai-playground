from typing import TypedDict


class AgentState(TypedDict):
    message: str            # user's input
    mode: str               # which route was picked
    history: list           # conversation history
    tool_results: list      # results from tool calls
    final_answer: str       # the response to show the user
