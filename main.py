"""LangGraph research assistant: plan, research, evaluate, and respond."""

import argparse
import json
import time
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
MAX_RESEARCH_ROUNDS = 2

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

def _last_previous_user_question(messages: list[Any]) -> str | None:
    """Return the most recent user message before the current user message."""
    user_indices = [
        index for index, message in enumerate(messages)
        if isinstance(message, HumanMessage)
        or (isinstance(message, dict) and message.get("role") in {"user", "human"})
    ]
    if len(user_indices) < 2:
        return None

    previous_user_index = user_indices[-2]
    previous_question = _message_content(messages[previous_user_index]).strip()
    return previous_question or None


def _history_before_current_question(messages: list[Any]) -> str:
    """Format earlier turns, excluding the current user question and node logs."""
    current_user_index = None
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage):
            current_user_index = index
            break
        if isinstance(message, dict) and message.get("role") in {"user", "human"}:
            current_user_index = index
            break

    if current_user_index is None:
        prior_messages = messages
    else:
        prior_messages = messages[:current_user_index]

    formatted: list[str] = []
    for message in prior_messages:
        if isinstance(message, HumanMessage):
            role = "User"
        elif isinstance(message, AIMessage):
            role = "Assistant"
        elif isinstance(message, dict):
            role_value = message.get("role", "")
            role = "User" if role_value in {"user", "human"} else "Assistant"
        else:
            continue

        content = _message_content(message).strip()
        if not content:
            continue
        # Do not feed internal progress messages back as conversational context.
        if content.startswith((
            "🔍 Researching:",
            "Research round ",
            "📊 Evaluation:",
            "📊 Research evaluation:",
            "📊 Evidence check:",
            "Answering from the conversation context",
        )):
            continue
        formatted.append(f"{role}: {content[:1400]}")

    # Keep a bounded amount of history for the local model's context window.
    return "\n\n".join(formatted[-10:])[-6500:] or "(No earlier conversation.)"

def _route_with_llm(topic: str, history: str) -> tuple[bool, str]:
    """Let the LLM decide whether the newest message needs research.

    Returns (needs_research, reason). Any failure falls back to research,
    which is the safe default.
    """
    prompt = f"""\
Decide how to handle the user's newest message.

Earlier conversation:
{history}

Newest user message:
{topic}

Choose exactly one route:
- "direct": small talk (greeting, thanks), a question about the conversation itself
  (for example what the user asked earlier), or a request to clarify, rephrase,
  summarize, compare, or continue something already present in the earlier conversation.
- "research": the message needs facts, definitions, explanations, comparisons, or current
  information that the earlier conversation does not already contain, or it may concern
  the local knowledge-base documents.

Rules:
- The user may make typos. Judge the meaning, not the spelling.
- If there is no earlier conversation, "direct" is only for greetings or small talk.
- When unsure, choose "research".

Return one JSON object only:
{{"route": "direct", "reason": "short reason"}}
"""
    try:
        # Same num_ctx as the other nodes so Ollama does not reload the model.
        llm = ChatOllama(model=MODEL_NAME, temperature=0, num_ctx=8192, format="json")
        response = llm.invoke(
            [
                SystemMessage(content="You are a routing classifier. Reply with JSON only."),
                HumanMessage(content=prompt),
            ]
        )
        decision = _extract_json_object(response.content)
        route = str(decision.get("route", "")).strip().lower()
        reason = str(decision.get("reason", "")).strip() or "no reason given"
        if route in {"direct", "research"}:
            return route == "research", reason
        return True, f"Unrecognised route {route!r}; defaulting to research."
    except Exception as error:
        return True, f"Routing failed ({error}); defaulting to research."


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
        output = {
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
        _write_json(PLANNER_OUTPUT, output)
        return output

    routing_started = time.perf_counter()
    needs_research, route_reason = _route_with_llm(
        topic, _history_before_current_question(messages)
    )
    routing_duration = round(time.perf_counter() - routing_started, 2)
    route_message = (
        f'🔍 Researching: "{topic}". I will consult web search and local documents.'
        if needs_research
        else "Answering from the conversation context; skipping web search and RAG."
    )

    output: dict = {
        "topic": topic,
        "search_results": Overwrite([]),
        "documents": Overwrite([]),
        "sources": Overwrite([]),
        "research_round": 0,
        # This flag is also used by the planner's conditional route.
        "needs_more_research": needs_research,
        "answer": "",
        "error": None,
        "messages": [AIMessage(content=route_message)],
    }
    print(
        f"Planner route: {'researcher' if needs_research else 'responder'} "
        f"({route_reason}) [{routing_duration}s]"
    )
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
    started = time.perf_counter()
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

        tool_calls = getattr(response, "tool_calls", []) or []
        if not tool_calls:
            tool_errors.append("The model did not select a research tool.")

        for tool_call in tool_calls:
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

    previous_error = state.get("error")
    combined_errors = [item for item in [previous_error, "; ".join(tool_errors) or None] if item]
    output : dict = {
        "search_results": new_search_results,
        "documents": new_documents,
        "sources": new_sources,
        "research_round": current_round + 1,
        "error": "; ".join(combined_errors) or None,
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
    duration = round(time.perf_counter() - started, 2)
    print(f"Research node completed in {duration}s")
    _write_json(RESEARCHER_OUTPUT, {**output, "duration_seconds": duration})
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
    started = time.perf_counter()

    search_results = state.get("search_results", [])
    documents = state.get("documents", [])
    research_round = state.get("research_round", 0)

    usable_web = [
        item for item in search_results
        if item.get("url") and len((item.get("snippet") or "").strip()) >= 40
    ]
    usable_documents = [
        item for item in documents
        if item.get("source") and len((item.get("content") or "").strip()) >= 40
    ]

    has_evidence = bool(usable_web or usable_documents)
    needs_more_research = not has_evidence and research_round < MAX_RESEARCH_ROUNDS

    if has_evidence:
        reasoning = (
            f"Found {len(usable_web)} usable web result(s) and "
            f"{len(usable_documents)} usable document chunk(s). "
            "Proceeding to synthesis; the responder must disclose evidence gaps."
        )
    elif needs_more_research:
        reasoning = "No usable evidence yet; allowing one more research attempt."
    else:
        reasoning = "Research limit reached without usable evidence; answering with a limitation notice."

    duration = round(time.perf_counter() - started, 3)
    output : dict = {
        "needs_more_research": needs_more_research,
        "messages": [AIMessage(content=f"📊 Evidence check: {reasoning}")],
    }
    print(f"Evidence check completed in {duration}s; more research={needs_more_research}")
    _write_json(EVALUATOR_OUTPUT, {**output, "duration_seconds": duration})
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
    started = time.perf_counter()
    print("Responder node running...")

    topic = state.get("topic", "")
    search_results = state.get("search_results", [])
    documents = state.get("documents", [])
    sources = state.get("sources", [])
    conversation_history = _history_before_current_question(state.get("messages", []))
    has_research_evidence = bool(search_results or documents)
    previous_question = _last_previous_user_question(state.get("messages", [])) or "(none)"
    research_attempted = state.get("research_round", 0) > 0

    evidence_blocks: list[str] = []
    source_number = 0

    for item in search_results:
        source_number += 1
        evidence_blocks.append(
            f"[{source_number}] WEB SOURCE\n"
            f"Title: {item.get('title', 'Untitled')}\n"
            f"URL: {item.get('url', 'N/A')}\n"
            f"Published date: {item.get('published_date') or 'N/A'}\n"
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

    evidence_text = "\n\n".join(evidence_blocks) or "No external or local research evidence was collected."
    error_text = state.get("error") or "None reported."

    if has_research_evidence:
        task_instructions = """This is a researched answer.
- Answer directly, then organize details into useful sections.
- Ground factual claims in the supplied evidence and use only its numbered citations.
- Do not invent sources, URLs, dates, statistics, or claims.
- Include a Sources section with the exact URL or local file for each cited source.
- State important gaps or uncertainty. Do not imply that source quantity proves correctness.
- Use the prior conversation only to resolve references such as 'that' or 'the previous topic'; do not treat it as research evidence."""
    elif research_attempted:
        task_instructions = """Research was attempted but returned no usable evidence.
- Say plainly that no supporting sources were found.
- You may give a cautious answer from general knowledge, clearly labelled as unverified.
- Do not include a Sources section or fabricated citation markers."""
    else:
        task_instructions = """This is a direct conversational answer; research tools were intentionally skipped.
- Answer using the prior conversation and your general knowledge.
- If the user asks about an earlier message/question, inspect the conversation history and identify the latest matching earlier user message. Do not mistake the current question for the previous one.
- If the user asks what they asked before, quote "The user's previous question" exactly.
- Do not claim that you searched the web or retrieved documents.
- Do not invent details that are not present in the conversation. If the requested history is absent, say so.
- Do not include a Sources section or fabricated citation markers."""

    prompt = f"""\
Current user question:
{topic}

Prior conversation (chronological):
{conversation_history}

The user's previous question (asked right before the current one):
{previous_question}

Collected research evidence:
{evidence_text}

Tool errors / limitations:
{error_text}

Instructions:
{task_instructions}

Write the answer in clear Markdown. Be direct and avoid unnecessary filler.
"""

    try:
        llm = ChatOllama(model=MODEL_NAME, temperature=0.1, num_ctx=8192)
        response = llm.invoke([
            SystemMessage(content="You are a precise research and conversation assistant. Never fabricate conversation history or citations."),
            HumanMessage(content=prompt),
        ])
        final_answer = _message_content(response).strip()
        if not final_answer:
            final_answer = "I couldn't generate an answer from the available context."
    except Exception as error:
        final_answer = f"Answer generation failed: {error}"

    duration = round(time.perf_counter() - started, 2)
    output : dict = {
        "answer": final_answer,
        "messages": [AIMessage(content=final_answer)],
    }
    print(f"Responder completed in {duration}s")
    _write_json(RESPONDER_OUTPUT, {**output, "duration_seconds": duration})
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
    graph_builder.add_edge("researcher", "evaluator")

    # Conditional Planner -> Researcher OR Planner -> Responder.
    def route_after_planner(state: ResearchState) -> Literal["researcher", "responder"]:
        return "researcher" if state.get("needs_more_research", False) else "responder"

    graph_builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {"researcher": "researcher", "responder": "responder"},
    )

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

        print("\n🔍 Working...\n")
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