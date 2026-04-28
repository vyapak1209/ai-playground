# AI Playground

A LangGraph-based agent with DSPy integration, featuring intelligent routing, human-in-the-loop (HITL) interactions, and PostgreSQL persistence.

## Features

- **Intelligent Routing**: Automatically routes requests to `direct` (simple Q&A) or `orchestrated` (complex multi-step tasks) handlers
- **Human-in-the-Loop**: Dynamic interrupts that pause execution to gather user input when needed
- **DSPy Integration**: Typed, optimizable LLM interactions with structured signatures
- **PostgreSQL Checkpointing**: Persistent conversation state across sessions
- **Task Orchestration**: Automatic task decomposition, parallel execution, and result synthesis

## Architecture

```
User Input
    │
    ▼
┌─────────────┐
│   Router    │  Classifies: direct or orchestrated
└──────┬──────┘
       │
   ┌───┴───┐
   │       │
   ▼       ▼
┌──────┐ ┌──────────────┐
│Direct│ │ Orchestrated │
│      │ │              │
│ HITL │ │ Plan → Exec  │
│  ↓   │ │ → Synthestic │
│Answer│ │     HITL     │
└──────┘ └──────────────┘
   │       │
   └───┬───┘
       ▼
   PostgreSQL
  (checkpoints)
```

## Project Structure

```
ai-playground/
├── main.py              # CLI entry point, graph builder
├── state.py             # AgentState definition
├── db.py                # PostgreSQL checkpointer utilities
├── dspy_modules.py      # DSPy signatures and modules
└── nodes/
    ├── __init__.py
    ├── router.py        # Decision maker (direct/orchestrated)
    ├── direct.py        # Simple conversations with HITL
    └── orchestrated.py  # Complex task planning with HITL
```

## Setup

### Prerequisites

- Python 3.11+
- PostgreSQL running locally

### Installation

```bash
# Clone the repo
git clone https://github.com/vyapak1209/ai-playground.git
cd ai-playground

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install langgraph langchain-anthropic python-dotenv
pip install langgraph-checkpoint-postgres "psycopg[binary]"
pip install dspy

# Create database
psql -c "CREATE DATABASE agent_db"
```

### Configuration

Create a `.env` file:

```
ANTHROPIC_API_KEY=your-api-key-here
DATABASE_URL=postgresql://username@localhost:5432/agent_db
```

## Usage

```bash
python main.py
```

### Commands

- **Enter message**: Send to the agent
- **`new`**: Start a new conversation thread
- **`quit`** or **`exit`**: Exit the CLI
- **Thread ID**: Enter an existing thread ID to resume a conversation

### Example Sessions

**Simple Q&A (direct mode):**
```
You: What is a closure in Python?
[Mode: direct]
Assistant: A closure is a function that remembers variables from its enclosing scope...
```

**Complex task with HITL (orchestrated mode):**
```
You: Ask me 5 questions about my diet, then give me personalized advice.

I need some information from you before I can complete this task:
----------------------------------------
  1. Do you eat breakfast regularly?
     Your answer: No, I usually skip it
  
  2. How many servings of vegetables do you eat daily?
     Your answer: Maybe 1-2
  ...
----------------------------------------

[Mode: orchestrated]
Assistant: Based on your responses, here are my personalized recommendations...
```

## DSPy Modules

| Module | Purpose |
|--------|---------|
| `Router` | Classifies requests as direct/orchestrated |
| `QuestionAnalyzer` | Detects if clarifying questions are needed |
| `DirectResponder` | Generates responses with optional context |
| `UserInputAnalyzer` | Detects if task requires user input |
| `TaskOrchestrator` | Plans, executes, and synthesizes complex tasks |

## Key Technologies

- [LangGraph](https://github.com/langchain-ai/langgraph) - Graph-based agent orchestration
- [DSPy](https://github.com/stanfordnlp/dspy) - Programmatic LLM interactions
- [LangChain](https://github.com/langchain-ai/langchain) - LLM framework
- [PostgreSQL](https://www.postgresql.org/) - State persistence

## License

MIT
