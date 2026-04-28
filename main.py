import uuid
from typing import Literal
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langgraph.types import Command
from state import AgentState
from nodes import decision_maker, direct_handler, orchestrated_handler
from db import get_checkpointer, get_thread_config

load_dotenv()


def route_by_mode(state: AgentState) -> Literal["direct", "orchestrated"]:
    """Route to the appropriate handler based on mode."""
    return state["mode"]


def build_graph(checkpointer=None):
    """Build and compile the agent graph."""

    graph = StateGraph(AgentState)

    graph.add_node("router", decision_maker)
    graph.add_node("direct", direct_handler)
    graph.add_node("orchestrated", orchestrated_handler)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_by_mode,
        {
            "direct": "direct",
            "orchestrated": "orchestrated"
        }
    )

    graph.add_edge("direct", END)
    graph.add_edge("orchestrated", END)

    return graph.compile(checkpointer=checkpointer)


def handle_interrupt(app, config):
    """
    Check for and handle any pending interrupt.
    Returns (has_interrupt, interrupt_data)
    """
    snapshot = app.get_state(config)

    if not snapshot.next:
        return False, None

    tasks = snapshot.tasks
    if not tasks:
        return False, None

    for task in tasks:
        if hasattr(task, 'interrupts') and task.interrupts:
            interrupt_data = task.interrupts[0].value
            return True, interrupt_data

    return False, None


def collect_answers(questions: list[str]) -> list[str]:
    """Prompt user to answer each question."""
    print("\n" + "-" * 40)
    answers = []
    for i, question in enumerate(questions, 1):
        print(f"\n  {i}. {question}")
        answer = input("     Your answer: ").strip()
        answers.append(answer)
    print("-" * 40)
    return answers


def handle_questions_interrupt(app, config, interrupt_data):
    """Handle an interrupt that requires user questions."""
    print(f"\n{interrupt_data.get('message', 'Please answer these questions:')}")
    answers = collect_answers(interrupt_data["questions"])
    result = app.invoke(Command(resume={"answers": answers}), config=config)
    return result


def main():
    with get_checkpointer() as checkpointer:
        app = build_graph(checkpointer=checkpointer)

        thread_id = input("Thread ID (press Enter for new): ").strip()
        if not thread_id:
            thread_id = str(uuid.uuid4())[:8]
        print(f"Thread: {thread_id}")

        config = get_thread_config(thread_id)

        # Check if resuming a thread with pending interrupt
        has_interrupt, interrupt_data = handle_interrupt(app, config)
        if has_interrupt and interrupt_data:
            print("\n[Resuming interrupted conversation...]")
            interrupt_type = interrupt_data.get("type", "")
            if interrupt_type in ("clarifying_questions", "information_gathering"):
                result = handle_questions_interrupt(app, config, interrupt_data)
                print(f"\n[Mode: {result['mode']}]")
                print(f"\nAssistant: {result['final_answer']}")

        print("\nAgent CLI - Type 'quit' to exit, 'new' for new thread")
        print("-" * 60)

        while True:
            try:
                message = input("\nYou: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if not message:
                continue

            if message.lower() in ("quit", "exit"):
                print("Goodbye!")
                break

            if message.lower() == "new":
                thread_id = str(uuid.uuid4())[:8]
                config = get_thread_config(thread_id)
                print(f"New thread: {thread_id}")
                continue

            # Invoke the graph
            result = app.invoke(
                {
                    "message": message,
                    "mode": "",
                    "history": [],
                    "tool_results": [],
                    "final_answer": ""
                },
                config=config
            )

            # Check if we hit an interrupt
            has_interrupt, interrupt_data = handle_interrupt(app, config)

            if has_interrupt and interrupt_data:
                interrupt_type = interrupt_data.get("type", "")
                if interrupt_type in ("clarifying_questions", "information_gathering"):
                    result = handle_questions_interrupt(app, config, interrupt_data)

            # Only print if we have a final answer
            if result.get("final_answer"):
                print(f"\n[Mode: {result['mode']}]")
                print(f"\nAssistant: {result['final_answer']}")
            elif not has_interrupt:
                print("\n[No response generated]")


if __name__ == "__main__":
    main()
