"""LangGraph research assistant: plan, research, evaluate, and respond."""

import argparse
import json
from typing import Any, Literal
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from state import ResearchState
from src.tools import retrieve_document, web_search


MODEL_NAME : str = "qwen3.5:9b"
MAX_RESEARCH_ROUNDS = 3

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
PLANNER_OUTPUT = ARTIFACT_DIR / "planner_output.json"
RESEARCHER_OUTPUT = ARTIFACT_DIR / "researcher_output.json"
EVALUATOR_OUTPUT = ARTIFACT_DIR / "evaluator_output.json"
RESPONDER_OUTPUT = ARTIFACT_DIR / "responder_output.json"

def _json_safe(value: Any) -> Any:
    """Convert LangGraph and LangChain objects into JSON-safe values."""

    # Overwrite is a LangGraph runtime update instruction.
    # Represent it as a marker in diagnostic files.
    if isinstance(value, Overwrite):
        return {"__type__": "LangGraph.Overwrite"}

    # Convert LangChain messages into ordinary dictionaries.
    if isinstance(value, BaseMessage):
        return {
            "type": value.type,
            "content": _json_safe(value.content),
        }

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    # Fallback for unexpected objects in diagnostic data.
    return repr(value)


def _write_json(path: Path, value: Any) -> None:
    """Write diagnostic artifacts without affecting graph execution."""

    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        safe_value = _json_safe(value)

        path.write_text(
            json.dumps(
                safe_value,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"[Artifact] Created: {path.resolve()}")

    except Exception as error:
        print(f"[Artifact] Failed to write {path}: {error}")


def _decode_tool_payload(raw_result: Any) -> dict[str, Any]:
    """Normalize a tool result to a dictionary, accepting JSON strings or dicts."""
    if isinstance(raw_result, dict):
        return raw_result
    if isinstance(raw_result, str):
        try:
            parsed = json.loads(raw_result)
        except json.JSONDecodeError:
            return {"error": "Tool returned invalid JSON.", "details": raw_result[:500]}
        return parsed if isinstance(parsed, dict) else {"error": "Tool result was not a JSON object."}
    return {"error": f"Unsupported tool result type: {type(raw_result).__name__}"}

def _message_content(message: Any) -> str:
    """Get text content from a LangChain message or message-like dictionary."""
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content", "")
    return content if isinstance(content, str) else ""

def _extract_json_object(content: Any) -> dict[str, Any]: # because all LLM return in json format
    """Extract the first JSON object from an LLM response."""
    if not isinstance(content, str):
        raise ValueError("LLM response content was not text.")

    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in LLM response.")

    parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON was not an object.")
    return parsed

def planner_node(state: ResearchState) -> dict[str, Any]:
    """Initialize a fresh research job while preserving conversation history."""
    print("Planner node running...")
    messages = state.get("messages", [])
    latest_user_message = next(
        (message for message in reversed(messages) if isinstance(message, HumanMessage)),
        None,
    )

    # Accommodate dict-form messages if a caller supplied them directly.
    if latest_user_message is None:
        latest_user_message = next(
            (
                message
                for message in reversed(messages)
                if isinstance(message, dict) and message.get("role") in {"user", "human"}
            ),
            None,
        )

    topic = _message_content(latest_user_message).strip() if latest_user_message else ""
    if not topic:
        return {
            "topic": "",
            "search_results": Overwrite([]),
            "documents": Overwrite([]),
            "sources": Overwrite([]),
            "research_round": 0,
            "needs_more_research": False,
            "answer": "",
            "error": "No user message found in the conversation history.",
            "messages": [AIMessage(content="I couldn't find a research question to process.")],
        }

    output: dict = {
        "topic": topic,
        "search_results": Overwrite([]),
        "documents": Overwrite([]),
        "sources": Overwrite([]),
        "research_round": 0,
        "needs_more_research": True,
        "answer": "",
        "error": None,
        "messages": [
            AIMessage(
                content=(
                    f'🔍 Researching: "{topic}". I will consult web search and local documents.'
                )
            )
        ],
    }
    _write_json(PLANNER_OUTPUT, output)
    return output


def research_node(state: ResearchState) -> dict[str, Any]:
    """
    Researcher node — uses an LLM to dynamically decide which tool(s) to call
    (web_search, retrieve_document, or both) based on the research topic and
    what has already been gathered.

    Responsibilities:
      1. Read the topic and existing results from state.
      2. Ask the LLM which tool(s) to invoke and with what queries.
      3. Execute the selected tools and accumulate results.
      4. Ask the LLM whether more research is needed.
      5. Update state with new results and the research loop flag.
    """
    print("Research node running...")
    topic : str = state.get("topic", "")
    existing_search_results : list = state.get("search_results", [])
    existing_documents : list = state.get("documents", [])
    current_round = state.get("research_round", 0)

    if not topic:
        return {
            "research_round": current_round + 1,
            "error": "Research topic is empty.",
        }

    # Build context summary of what we already know
    search_summary : str = ""
    if existing_search_results:
        search_summary = "\n".join(
            f"  - {r.get('title', 'Untitled')}: {r.get('url', 'N/A')}"
            for r in existing_search_results[-10:]
        )
    else:
        search_summary = "  (none yet)"

    doc_summary = ""
    if existing_documents:
        doc_summary = "\n".join(
            f"  - {d.get('source', 'Unknown')} (chunk {d.get('chunk', 'N/A')})"
            for d in existing_documents[-10:]
        )
    else:
        doc_summary = "  (none yet)"

    prompt = f"""\
You are a research assistant gathering information about: "{topic}"

What we've already found:
Web search results ({len(existing_search_results)}):
{search_summary}

Document retrievals ({len(existing_documents)}):
{doc_summary}

Available tools:
- web_search(query): Search the internet for relevant, up-to-date information
- retrieve_document(query): search local Markdown/text knowledge-base files.

Choose the tool or tools that would add useful evidence. You may call both.
Do not call a tool again for a source already represented in the evidence unless
there is a materially different query. If the evidence is already sufficient,
do not call any tool. Use the tool schemas directly; do not return a JSON plan.
"""
    new_search_results: list[dict[str, Any]] = []
    new_documents: list[dict[str, Any]] = []
    new_sources: list[str] = []
    tool_errors: list[str] = []

    known_web_urls = {
        str(item.get("url"))
        for item in existing_search_results
        if item.get("url")
    }
    known_document_chunks = {
        (str(item.get("source")), str(item.get("chunk", item.get("chunk_index", ""))))
        for item in existing_documents
    }
    known_source_refs = set(state.get("sources", []))

    tool_map = {
        "web_search": web_search,
        "retrieve_document": retrieve_document,
    }

    try:
        # Build the Ollama LLM with tool calling
        llm = ChatOllama(model=MODEL_NAME, temperature=0, num_ctx=8192)

        # Call LLM with tool binding
        response = llm.bind_tools(list(tool_map.values())).invoke(
            [
                SystemMessage(
                    content=(
                        "You are a research agent. Select tools only when they add "
                        "relevant evidence. Do not invent tool results."
                    )
                ),
                HumanMessage(content=prompt),
            ]
        )

        for tool_call in getattr(response, "tool_calls", []) or []:
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("args", {})
            selected_tool = tool_map.get(tool_name)
            if selected_tool is None:
                tool_errors.append(f"Model requested unknown tool: {tool_name}")
                continue

            try:
                raw_result = selected_tool.invoke(tool_args)
                payload = _decode_tool_payload(raw_result)
            except Exception as error:
                tool_errors.append(f"{tool_name} failed: {error}")
                continue

            if payload.get("error"):
                detail = payload.get("details")
                suffix = f" ({detail})" if detail else ""
                tool_errors.append(f"{tool_name}: {payload['error']}{suffix}")
                continue

            for item in payload.get("results", []):
                if not isinstance(item, dict):
                    continue

                if tool_name == "web_search":
                    url = item.get("url")
                    if not url or str(url) in known_web_urls:
                        continue
                    normalized = {
                        "title": item.get("title") or "Untitled",
                        "url": str(url),
                        "snippet": item.get("snippet") or item.get("content") or "",
                        "score": item.get("score"),
                        "published_date": item.get("published_date"),
                    }
                    new_search_results.append(normalized)
                    known_web_urls.add(str(url))
                    source_ref = str(url)
                else:
                    source = item.get("source")
                    chunk = item.get("chunk", item.get("chunk_index", ""))
                    identity = (str(source), str(chunk))
                    if not source or identity in known_document_chunks:
                        continue
                    normalized = {
                        "source": str(source),
                        "chunk": chunk,
                        "content": item.get("content") or "",
                        "score": item.get("score"),
                    }
                    new_documents.append(normalized)
                    known_document_chunks.add(identity)
                    source_ref = f"data/{source}"

                if source_ref not in known_source_refs:
                    new_sources.append(source_ref)
                    known_source_refs.add(source_ref)

    except Exception as error:
        tool_errors.append(f"Research model failed: {error}")

    error_message = "; ".join(tool_errors) if tool_errors else None
    output : dict = {
        "search_results": new_search_results,
        "documents": new_documents,
        "sources": new_sources,
        "research_round": current_round + 1,
        "error": error_message,
        "messages": [
            AIMessage(
                content=(
                    f"Research round {current_round + 1}: added "
                    f"{len(new_search_results)} web results and "
                    f"{len(new_documents)} document chunks."
                )
            )
        ],
    }
    _write_json(RESEARCHER_OUTPUT, output)
    return output



def evaluator_node(state: ResearchState) -> dict[str, Any]:
    """
    Evaluator node — decides whether the collected research is sufficient
    to answer the user's query, or whether more research is needed.

    Responsibilities:
      1. Read the topic, search results, and documents from state.
      2. Ask the LLM to evaluate the quality and completeness of the research.
      3. Return updated state with the decision.
    """
    print("Evaluator node running...")

    topic = state.get("topic", "")
    search_results = state.get("search_results", [])
    documents = state.get("documents", [])
    research_round = state.get("research_round", 0)

    if research_round >= MAX_RESEARCH_ROUNDS:
        reasoning = f"Reached the maximum of {MAX_RESEARCH_ROUNDS} research rounds." 
        return {
            "needs_more_research": False,
            "messages": [AIMessage(content=f"📊 Evaluation: {reasoning} Proceeding with available evidence.")]
        }

    search_summary = "\n".join(
        f'- {item.get("title", "Untitled")}: {item.get("snippet", "")[:250]}'
        for item in search_results[-10:]
    ) or "(none)"
    document_summary = "\n".join(
        f'- {item.get("source", "Unknown")} (chunk {item.get("chunk", "N/A")}): '
        f'{item.get("content", "")[:250]}'
        for item in documents[-10:]
    ) or "(none)"

    prompt = f"""\
You are a research evaluator. The user wants to research: "{topic}"

Here is what has been gathered so far:

Web search results ({len(search_results)}):
{search_summary}

Local documents ({len(documents)}):
{document_summary}

Decide whether the evidence is relevant, sufficiently diverse, and adequate
for a useful answer. A large number of weak or repetitive results is not enough.
If the evidence is insufficient and another search could reasonably improve it,
set sufficient to false. If no evidence was found, set sufficient to false.

Return one JSON object only:
{{
  "sufficient": true,
  "reasoning": "brief explanation"
}}
"""

    try:
        llm = ChatOllama(model=MODEL_NAME, temperature=0, num_ctx=8192)
        response = llm.invoke(
            [
                SystemMessage(content="You evaluate research evidence objectively."),
                HumanMessage(content=prompt),
            ]
        )
        evaluation = _extract_json_object(response.content)
        sufficient = bool(evaluation.get("sufficient", False))
        reasoning = str(evaluation.get("reasoning", "No reasoning supplied."))
        needs_more_research = not sufficient
        evaluation_error = None

    except Exception as error:
        # Do not loop forever because the evaluator returned malformed output.
        # Let the responder produce a caveated answer from the available evidence.
        sufficient = False
        needs_more_research = False
        reasoning = f"Could not evaluate evidence reliably: {error}"
        evaluation_error = str(error)

    if research_round >= MAX_RESEARCH_ROUNDS:
        needs_more_research = False
    
    existing_error = state.get("error")
    combined_error = "; ".join(
        item for item in [existing_error, evaluation_error] if item
    ) or None

    output : dict = {
        "needs_more_research": needs_more_research,
        "error": combined_error,
        "messages": [AIMessage(content=(
                    f"📊 Research evaluation: "
                    f"{'Sufficient' if sufficient else 'Insufficient'} — {reasoning}"
                ))],
    }
    _write_json(EVALUATOR_OUTPUT, output)
    return output

def responder_node(state: ResearchState) -> dict[str, Any]:
    """
    Responder node — synthesizes all collected research into a coherent,
    well-sourced answer for the user.

    Responsibilities:
      1. Read the topic, search results, documents, and sources from state.
      2. Use the LLM to synthesize a comprehensive answer.
      3. Include source citations in the response.
    """
    print("Responder node running...")

    topic = state.get("topic", "")
    search_results = state.get("search_results", [])
    documents = state.get("documents", [])
    sources = state.get("sources", [])

    evidence_blocks: list[str] = []
    source_number = 0

    for item in search_results:
        source_number += 1
        evidence_blocks.append(
            f"[{source_number}] WEB SOURCE\n"
            f"Title: {item.get('title', 'Untitled')}\n"
            f"URL: {item.get('url', 'N/A')}\n"
            f"Published date: {item.get('published_date' or 'N/A')}\n"
            f"Evidence: {item.get('snippet', item.get('content', ''))[:1200]}\n" # max char 1200
        )

    for item in documents:
        source_number += 1
        evidence_blocks.append(
            f"[{source_number}] LOCAL DOCUMENT\n"
            f"File: {item.get('source', 'Unknown')}\n"
            f"Chunk: {item.get('chunk', 'N/A')}\n"
            f"Evidence: {item.get('content', '')[:1600]}"
        )

    evidence_text = "\n\n".join(evidence_blocks) or "No research evidence was retrieved."
    error_text = state.get("error") or "None reported."

    prompt = f"""\
Answer the user's research question: "{topic}"

You have gathered the following research:

Collected evidence:
{evidence_text}

Operational errors or limitations:
{error_text}

Write a clear, well-organized answer in Markdown. Requirements:
1. Start with a direct answer to the question.
2. Organize the explanation into useful sections.
3. Cite factual claims using the exact numbered references above, e.g. [1].
4. Do not invent references, URLs, document contents, dates, or facts.
5. Include a Sources section listing the exact URL or local file for each citation.
6. Distinguish supported facts from reasonable interpretation.
7. If evidence is missing or weak, state the limitation instead of pretending
   the research is comprehensive.
"""

    try:
        llm = ChatOllama(model=MODEL_NAME, temperature=0.2, num_ctx=16384)
        response = llm.invoke([
            SystemMessage(content="You are a careful research synthesizer. Ground every factual claim in the supplied evidence."),
            HumanMessage(content=prompt),
        ])
        final_answer = _message_content(response).strip()
        if not final_answer:
            final_answer = "I couldn't generate an answer from the available research evidence."
    except Exception as error:
        final_answer = (
            "I gathered the available research, but answer generation failed.\n\n"
            f"Error: {error}"
        )

    output : dict = {
        "answer": final_answer,
        "messages": [AIMessage(content=final_answer)],
    }
    _write_json(RESPONDER_OUTPUT, output)
    return output



def tools():
    """Return the list of available tools for the research agent."""
    return [web_search, retrieve_document]

def build_graph():
    # Build the LangGraph graph
    graph_builder = StateGraph(ResearchState)

    # Add nodes
    graph_builder.add_node("planner", planner_node)
    graph_builder.add_node("researcher", research_node)
    graph_builder.add_node("evaluator", evaluator_node)
    graph_builder.add_node("responder", responder_node)

    # Add edges
    graph_builder.add_edge(START, "planner")
    graph_builder.add_edge("planner", "researcher")
    # graph_builder.add_edge("planner", "responder")
    graph_builder.add_edge("researcher", "evaluator")

    # Conditional edge: evaluator -> researcher (if more research needed) or responder (if sufficient)
    def route_after_evaluator(state: ResearchState) -> Literal["researcher", "responder"]:
        if state.get("needs_more_research", False):
            return "researcher"
        return "responder"

    graph_builder.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {"researcher": "researcher", "responder": "responder"},
    )

    # Final edge
    graph_builder.add_edge("responder", END)

    return graph_builder.compile(checkpointer=MemorySaver())


def main() -> None:
    """
    Interactive CLI mode for the Research Assistant Agent.

    Usage:
        python main.py               # Interactive mode
        python main.py --demo         # Run built-in demo
    """
    parser = argparse.ArgumentParser(description="LangGraph Research Assistant")
    parser.add_argument("--demo", action="store_true", help="Run a built in demo query")
    args = parser.parse_args()

    graph = build_graph()
    thread_id = "demo-thread" if args.demo else "main-thread"
    config = {"configurable": {"thread_id": thread_id}}

    if args.demo:
        # Demo: run with a sample query
        user_query = "Tell me about PulseStack's authentication and rate limiting features"
        print(f"🔍 Demo: Researching '{user_query}'\n")
        result = graph.invoke({"messages": [HumanMessage(content=user_query)]}, config=config)
        print(result.get("answer", "No answer was produced."))
        return

    # Interactive mode
    print("=" * 60)
    print("  Research Assistant Agent — Powered by LangGraph + Ollama")
    print(f"  Model:{MODEL_NAME}")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 60)

    while True:
        try:
            user_query = input("\n🔍 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        if not user_query:
            continue
        if user_query.lower() in ("quit", "exit", "q"):
            print("\n\nGoodbye! 👋")
            break

        print("\n🔍 Researching...\n")
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=user_query)]},
                config=config,
            )

            print("\n" + "=" * 60)
            print("📝 Answer")
            print("=" * 60)
            print(result.get("answer", "No answer was produced."))
            print("=" * 60)

        except Exception as error:
            print(f"\n❌ Error: {error}")


if __name__ == "__main__":
    main()