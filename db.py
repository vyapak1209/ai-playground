import os
from contextlib import contextmanager
from langgraph.checkpoint.postgres import PostgresSaver


@contextmanager
def get_checkpointer():
    """
    Context manager that provides a PostgreSQL checkpointer.
    Handles connection setup and cleanup automatically.
    
    Usage:
        with get_checkpointer() as checkpointer:
            app = build_graph(checkpointer=checkpointer)
            app.invoke(...)
    """
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is not set")
    
    with PostgresSaver.from_conn_string(database_url) as checkpointer:
        checkpointer.setup()
        yield checkpointer


def get_thread_config(thread_id: str) -> dict:
    """Create a config dict for a given thread ID."""
    return {"configurable": {"thread_id": thread_id}}
