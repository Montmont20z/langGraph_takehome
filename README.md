# Research Assistant Agent (LangGraph)

A multi-turn research assistant built with **LangGraph**, a local LLM served by **Ollama** (`qwen3.5:9b`), and two tools: **Tavily web search** and **local TF-IDF document retrieval**. It answers with numbered citations, remembers the conversation across turns, and skips the research loop entirely when a message can be answered from the conversation alone (**Planner → Responder** fast path).

---

## Setup

### Prerequisites

- Python 3.11+ (developed on 3.13)
- [Ollama](https://ollama.com) installed and running
- A [Tavily](https://tavily.com) API key for web search

### Install

```bash
cd langGraph_takehome
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configure

Create a `.env` file in the project root:

```
TAVILY_API_KEY=your_key_here
```

Pull the model (the name is set by `MODEL_NAME` in `main.py`):

```bash
ollama pull qwen3.5:9b
```

Put any `.md` or `.txt` files you want searchable in `data/`. The repo includes sample PulseStack API docs (authentication, rate limits, webhooks, pricing and plans, privacy).

### Run

```bash
python main.py            # interactive multi-turn CLI
python main.py --demo     # built-in demo query
```

Type `quit`, `exit`, or `q` to stop.

### Test

```bash
python -m pytest
```

---

## Demo walkthrough

A multi-turn session that exercises tools, the fast path, and state:

```
You: Tell me about PulseStack's authentication and rate limiting features
     → Planner route: researcher       (tools called: web_search / retrieve_document)
     → Answer with [1] [2] citations and a Sources section

You: Summarize that in three bullet points
     → Planner route: responder        (no research; answered from conversation history)

You: What was my first question?
     → Planner route: responder        (history is persisted by MemorySaver)
```

Check `artifacts/planner_output.json` and `artifacts/researcher_output.json` after each turn to see what each stage produced.

---

## Architecture

```mermaid
flowchart TD
    start_node(["START"])
    plan["Planner<br/>LLM routes the query"]
    research["Researcher<br/>LLM selects tools"]
    tools["Tools<br/>web_search (Tavily)<br/>retrieve_document (TF-IDF)"]
    evaluate["Evaluator<br/>deterministic evidence check"]
    respond["Responder<br/>cited answer"]
    end_node(["END"])

    start_node --> plan
    plan -- "needs research" --> research
    plan -. "direct answer: skip research" .-> respond
    research <--> tools
    research --> evaluate
    evaluate -. "no usable evidence and rounds left" .-> research
    evaluate -- "evidence found or round limit reached" --> respond
    respond --> end_node

    classDef terminal fill:#ffffff,stroke:#e5e7eb,stroke-width:1.5px,color:#374151
    classDef core fill:#ececff,stroke:#a3a3d1,stroke-width:1.5px,color:#1f2937
    classDef toolNode fill:#ffffff,stroke:#e5e7eb,stroke-width:1.5px,color:#374151

    class start_node,end_node terminal
    class plan,research,evaluate,respond core
    class tools toolNode
```

Solid arrows are always taken when their condition is met; dotted arrows are the alternative branch of a conditional edge.

### Planner → Responder fast path

Not every message needs research. Greetings, "what was my last question?", or "summarize that in three bullets" can be answered from the conversation history. For those, the planner routes **directly to the responder**, which skips the researcher (LLM tool selection plus web/RAG calls) and the evaluator.

- The planner asks the LLM to classify the newest message as `direct` or `research`, given the earlier conversation. It judges meaning rather than keywords, so typos and paraphrases are handled.
- If the router fails (bad JSON, unknown route, Ollama error), it **falls back to research**, so a routing failure never silently skips research.
- The planner logs its decision and reason, for example `Planner route: responder (<reason>) [1.8s]`.
- The cost is one small LLM call per turn. In exchange, a direct turn avoids at least one full research round, which takes several seconds on a local 9B model.

---

## Node descriptions

| Node | Responsibility |
|------|----------------|
| **Planner** | Extracts the latest user message as the topic, resets per-turn evidence (`Overwrite([])`), and asks the LLM to choose `research` or `direct`. Sets `needs_more_research` as the route flag for the conditional edge. |
| **Researcher** | An LLM with tools bound (`bind_tools`) decides whether to call `web_search`, `retrieve_document`, or both. Tool results are normalized, de-duplicated against evidence already collected, and appended to state. Tool failures are recorded in `error` rather than raised. |
| **Evaluator** | A deterministic gate. Evidence counts as usable if a web result has a URL and a snippet of at least 40 characters, or a document chunk has a source and at least 40 characters of content. No usable evidence and rounds remaining → loop back to the researcher; otherwise → responder. |
| **Responder** | Synthesizes the final Markdown answer. It has three modes: **researched** (cited, with a Sources section), **research attempted but empty** (states that no sources were found; any general-knowledge answer is labelled unverified), and **direct** (answers from conversation history, no fabricated citations). |

## Edges

| Edge | Type | Condition |
|------|------|-----------|
| START → planner | Deterministic | Always |
| planner → researcher | Conditional | `needs_more_research == True` (LLM chose `research`) |
| planner → responder | Conditional | `needs_more_research == False` (LLM chose `direct`) |
| researcher → evaluator | Deterministic | Always |
| evaluator → researcher | Conditional (loop) | No usable evidence **and** `research_round < MAX_RESEARCH_ROUNDS` (2) |
| evaluator → responder | Conditional | Evidence found, or round limit reached |
| responder → END | Deterministic | Always |

---

## State

Defined in `state.py` as a `TypedDict` with `Annotated` reducers:

```python
class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]   # conversation history (persists across turns)
    topic: str                                # current user question (overwritten each turn)
    search_results: Annotated[list, add]      # accumulated web results
    documents: Annotated[list, add]           # accumulated local document chunks
    sources: Annotated[list, add]             # accumulated source references
    research_round: int                       # loop counter
    needs_more_research: bool                 # control-flow flag (route + loop)
    answer: str                               # final user-facing response
    error: Optional[str]                      # tool/model errors, disclosed by the responder
```

| Field | Strategy | Why |
|-------|----------|-----|
| `messages` | `add_messages` | Appends, so history persists across turns |
| `search_results`, `documents`, `sources` | `operator.add` | Accumulate across research rounds within one turn |
| everything else | overwrite | Always holds the latest value |

**State persistence:** the graph is compiled with `MemorySaver` and invoked with a fixed `thread_id`, so `messages` survives between turns of the same session. Because the list reducers would otherwise carry evidence from the previous question into the next one, the planner resets them each turn with `Overwrite([])`. Conversation history is kept; evidence is not. Node progress messages (`🔍 Researching…`, `📊 Evidence check…`) are filtered out before history is passed back to the LLM.

---

## Tools (`src/tools.py`)

| Tool | Description | Error handling |
|------|-------------|----------------|
| `web_search(query)` | Tavily search (`search_depth="basic"`, up to 5 results) returning title, URL, snippet, score, and published date. | Empty query, missing `TAVILY_API_KEY`, or API failure → returns a JSON error object instead of raising. |
| `retrieve_document(query)` | Retrieves the top 5 chunks from local `.md`/`.txt` files in `data/` using **TF-IDF + cosine similarity**. | Empty query, empty or missing index, no matching terms, or any exception → returns a JSON error/empty-result object. |

### Why TF-IDF for local documents

TF-IDF is easy to implement, needs no model download or GPU, runs instantly on a small knowledge base, and is deterministic and easy to debug. Documents are split into paragraph chunks, vectorized with unigrams and bigrams (English stop words removed), and the index is built once and cached per process.

The trade-off is that TF-IDF matches **words, not meaning**: a query using different vocabulary from the document will miss. Given more time, I would replace it with **embedding-based retrieval** (a sentence-embedding model plus a vector store).

---

## Artifacts (`artifacts/`)

Every stage writes a JSON snapshot of its output to `artifacts/`. These files exist to **verify the output of each stage** and to debug the graph. Because each file is a self-contained record of one stage, it can also be handed to a **stateless LLM** (or a person) for inspection, grading, or replay, with no graph state or chat history required.

| File | Written by | Contents |
|------|-----------|----------|
| `planner_output.json` | Planner | Topic, route flag, reset markers |
| `researcher_output.json` | Researcher | New results from the latest round, round number, errors, `duration_seconds` |
| `evaluator_output.json` | Evaluator | Decision, reasoning, `duration_seconds` |
| `responder_output.json` | Responder | Final answer, `duration_seconds` |
| `web_search_output.json` | `web_search` | Raw search payload |
| `index_output.json` | Index builder | Chunks in the TF-IDF index |
| `doc_search_output.json` | `retrieve_document` | Raw retrieval payload |

Artifacts reflect the **latest run only**; each file is overwritten. Writing is best-effort: a failure is logged and never stops the graph.

---

## Project structure

```
langGraph_takehome/
├── main.py              # Graph nodes, routing, graph assembly, CLI
├── state.py             # ResearchState (TypedDict + reducers)
├── src/
│   └── tools.py         # web_search (Tavily) and retrieve_document (TF-IDF)
├── data/                # Local knowledge base (.md / .txt)
├── artifacts/           # Per-stage JSON output (generated)
├── test/                # Planner, researcher, evaluator/responder tests
├── test_tools.py        # Tool tests
├── requirements.txt
└── README.md
```

---


## Requirements coverage

| Requirement | Where |
|-------------|-------|
| Takes a research topic as input | CLI → `planner_node` |
| At least 2 tools | `web_search`, `retrieve_document` |
| Conversation state across turns | `messages` + `MemorySaver` + `thread_id` |
| Sources in answers | Numbered citations and a Sources section in the responder |
| LangGraph, 3+ nodes | Planner, Researcher, Evaluator, Responder |
| Conditional edges on agent decisions | `planner →` (LLM route) and `evaluator →` (evidence check) |
| Tool/function calling | `llm.bind_tools([...])` in the researcher |
| Error handling | See below |

### Error handling

- **Tool errors** (missing API key, network failure, empty index, invalid JSON) are returned as error objects, collected into `state["error"]`, and disclosed by the responder instead of crashing.
- **Router failure** falls back to research.
- **No tool selected** by the researcher is recorded as an error.
- **No evidence after the round limit** produces an answer that states no sources were found, with no invented citations.
- **Artifact write failures** are logged and ignored.

---

## Design decisions and trade-offs

1. **LLM planner for routing.** The planner decides by meaning whether a query needs research, which handles typos and paraphrases without rules. *Trade-off:* one extra small LLM call per turn, and a 9B model can misroute edge cases. The router is biased toward research when unsure, and its reason is logged for tuning.
2. **Deterministic evaluator.** An earlier version used an LLM to judge sufficiency. It was replaced with a cheap evidence check that takes effectively no time, avoids another LLM round trip, and cannot return malformed JSON. *Trade-off:* it checks that usable evidence exists, not how relevant it is. The responder is instructed to disclose gaps and weak evidence.
3. **Local model via Ollama.** There are no per-token costs and the data stays on the machine. *Trade-off:* slower than hosted models, especially synthesis. Context is capped at 8192 tokens, with bounded history.
4. **TF-IDF retrieval.** See [above](#why-tf-idf-for-local-documents).
5. **`MemorySaver` checkpointer.** Zero setup for multi-turn state. *Trade-off:* in-memory only, so history is lost on restart.
6. **Per-turn evidence reset.** Using `Overwrite([])` keeps list reducers useful for accumulation within a turn without leaking evidence across turns.
7. **Stage artifacts.** Inspectable, replayable outputs for each stage, at the cost of a few small disk writes per turn.

## Challenge faced and solution

**Challenge:** Follow-up questions such as "what was my last question?" were being sent through web search and RAG, which was slow and returned irrelevant evidence. My first fix was keyword and regex rules in the planner, but it was brittle: a single typo ("quesetion") defeated it, and each new phrasing needed another rule.

**Solution:** I moved the decision into the planner as an LLM classification over the conversation history, with a conditional edge `planner → researcher | responder`. The router falls back to research on any failure, and the responder receives the exact previous user question, so history lookups stay accurate without rules. The planner's reason and timing are logged, which makes misroutes easy to diagnose.

## What I'd improve with more time

1. **Embedding-based retrieval** instead of TF-IDF, with a vector store and optional re-ranking.
2. **Relevance-aware evaluation**: an LLM or scoring step that judges relevance and coverage, with the cheap check as a first gate.
3. **Persistent checkpointing** with SQLite or Postgres so conversations survive restarts.
4. **Streaming output** of node progress and the final answer through LangGraph's streaming API.
5. **Parallel tool calls** and a research **subgraph** for modularity.
6. **Citation verification**: check that each cited claim is supported by its source.
7. **Evaluation suite** for routing accuracy, answer quality, and citation correctness, using the stage artifacts as test fixtures.
8. **Human-in-the-loop** interrupt points for reviewing search results.