# Research Assistant Agent — LangGraph

A multi-step research assistant built with **LangGraph** that takes a research topic, uses tools to gather information, and provides well-sourced answers with conversation state persistence across turns.

---

## Architecture Diagram
```mermaid
flowchart TD
    start_node(["START"])

    subgraph agent_graph[" "]
        direction TB
        plan["Plan / Route Query"]
        research["Research Agent"]
        evaluate["Evaluate Evidence"]
        synthesize["Synthesize Answer"]
        tools["Tools (Search / RAG)"]
        fallback["Error / Fallback Handler"]

        plan --> research
        plan -.-> synthesize
        research <--> tools
        research --> evaluate
        evaluate -.-> research
        evaluate --> synthesize
        tools --> fallback
        fallback --> synthesize
    end

    start_node --> plan
    synthesize --> end_node(["END"])

    classDef terminal fill:#ffffff,stroke:#e5e7eb,stroke-width:1.5px,color:#374151
    classDef core fill:#ececff,stroke:#a3a3d1,stroke-width:1.5px,color:#1f2937
    classDef toolNode fill:#ffffff,stroke:#e5e7eb,stroke-width:1.5px,color:#374151
    classDef fallbackNode fill:#f9ebe6,stroke:#c99a8b,stroke-width:1.5px,color:#374151

    class start_node,end_node terminal
    class plan,research,evaluate,synthesize core
    class tools toolNode
    class fallback fallbackNode

    style agent_graph fill:none,stroke:#d1d5db,stroke-width:1.5px,stroke-dasharray:5 5

```

## Node Descriptions

| Node | Responsibility |
|------|---------------|
| **Planner** | Receives the user's query, extracts the research topic, and initializes the state. Determines the initial search strategy. |
| **Researcher** | decide whether to call `web_search` tool to find relevant sources, or calls `retrieve_document` for deeper content. Accumulates results in state. Decides whether more research is needed based on result quality and quantity. |
| **Evaluator** | decide whether the information retrieve from local document or web is sufficient to create a response 
| **Responder** | Synthesizes all collected research into a coherent answer, cites sources with URLs, and formats the response for the user. |

## Edge Types

| Edge | Type | Condition |
|------|------|-----------|
| START → planner | Deterministic | Always executed |
| planner → researcher | Deterministic | Always executed |
| researcher → responder | Conditional | `needs_more_research == False` |
| researcher → researcher | Conditional (loop) | `needs_more_research == True` |
| responder → END | Deterministic | Always executed |

## State Schema

```python
class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]   # Conversation history (accumulates)
    topic: str                                # Current research topic
    search_results: Annotated[list, add]      # Accumulated search results
    documents: Annotated[list, add]           # Accumulated document content
    sources: Annotated[list, add]             # Accumulated source references
    needs_more_research: bool                 # Control flow flag
    error: Optional[str]                      # Error message (if any)
```


Reduction Strategies:

add_messages — Appends new messages to history (LangGraph built-in)
operator.add — Concatenates lists (for search_results, documents, sources)
No annotation — Overwrites (for topic, needs_more_research, error)
Tools
Tool	Description	Error Handling
web_search(topic)	Searches a knowledge base for the topic; returns up to 3 results with title, URL, snippet	Catches exceptions, returns error result dict instead of crashing
retrieve_document(topic, url)	Fetches detailed content from a source URL	Catches exceptions, returns error content string
Setup Instructions
Prerequisites
Python 3.11+
pip or uv
Installation
```bash
cd langGraph_takehome
pip install -r requirements.txt
```


### Run
```bash
# Interactive CLI mode
python main.py

# Or run the built-in demo
python main.py --demo
```


## Design Decisions & Trade-offs

### 1. Simulated Tools vs. Real API Calls

__Decision:__ Use simulated tools with a local knowledge base. __Rationale:__ Self-contained demo that works without API keys, secrets, or network access. Easy to reproduce and debug. __Trade-off:__ Not production-ready; swapping in real search (Tavily, DuckDuckGo) or document retrieval (vector store) is straightforward.

### 2. Conditional Edge for Research Loop

__Decision:__ Use a boolean `needs_more_research` flag instead of an LLM-based router. __Rationale:__ Deterministic control flow is easier to debug, test, and reason about. __Trade-off:__ Less flexible than an LLM router, but more predictable and faster.

### 3. State Persistence with MemorySaver

__Decision:__ Use LangGraph's `MemorySaver` checkpointer. __Rationale:__ Provides conversation history persistence with zero setup. Easily swappable for SQLite or Postgres. __Trade-off:__ In-memory storage is lost on process restart.

### 4. TypedDict with Annotated Fields

__Decision:__ Use LangGraph's `TypedDict` + `Annotated` pattern. __Rationale:__ Explicit, type-safe, and declarative about how each field is updated. __Trade-off:__ Slightly more boilerplate than a plain dict, but clarity and correctness are worth it.

## What I'd Improve With More Time

1. __Real Tool Integration__ — Tavily/DuckDuckGo for web search, vector store for document retrieval.
2. __LLM Integration__ — Real LLM (OpenAI, Anthropic) for nuanced analysis and synthesis.
3. __Streaming Output__ — Show intermediate steps in real-time via LangGraph's streaming API.
4. __Subgraphs__ — Extract the research loop into a subgraph for modularity.
5. __Human-in-the-Loop__ — Add interrupt points for human review of search results.
6. __Parallel Tool Calls__ — Fetch multiple documents simultaneously.
7. __Evaluation Suite__ — Automated tests for answer quality and source citation accuracy.

## Challenge Faced & Solution

__Challenge:__ Managing state accumulation correctly across the research loop. When the researcher node loops back on itself, search results and documents need to accumulate (not overwrite), while the `needs_more_research` flag needs to be updated each iteration.

__Solution:__ Using LangGraph's `Annotated` pattern with the correct reduction operator for each field:

- `Annotated[list, add]` for `search_results`, `documents`, and `sources` — ensures results accumulate across loop iterations.
- No annotation for `needs_more_research` — ensures the flag is overwritten each iteration with the latest decision.
- `add_messages` for `messages` — LangGraph's built-in reducer that appends new messages while preserving conversation history.

This declarative approach eliminates the need to manually manage state merging logic and makes the graph's behavior predictable and easy to reason about.


---

## Summary of All Files

| File | Purpose | Lines |
|------|---------|-------|
| `state.py` | State definition with TypedDict + Annotated fields | ~52 |
| `tools.py` | Two simulated tools (web_search, retrieve_document) with error handling | ~170 |
| `agent.py` | Three nodes (planner, researcher, responder) + conditional routing + graph assembly | ~180 |
| `main.py` | CLI with interactive and demo modes | ~110 |
| `requirements.txt` | Python dependencies | 3 |
| `README.md` | Architecture diagram, design docs, setup instructions | ~180 |

**Toggle to Act mode** and I'll create all files in the project directory at once.
