import json

import sys
import argparse
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from state import ResearchState

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages import AIMessage
from src.tools import web_search, retrieve_document

def planner_agent(state: ResearchState) -> ResearchState:
    """
    Planner node — receives the user's query, extracts the research topic,
    initializes the state, and determines the initial search strategy.

    Responsibilities:
      1. Extract the research topic from the last user message.
      2. Append a system message acknowledging the topic.
      3. Initialize the research loop flag so the researcher runs at least once.

    Always routes to the researcher node (deterministic edge).
    """
    # 1. Get the latest user message from conversation history
    last_message = state.get("messages", [])[-1] if state.get("messages") else None # get the last message only, not all history message

    if not last_message or not last_message.content:
        return {
            "topic": "",
            "needs_more_research": False,
            "error": "No user message found in the conversation history.",
        }

    user_query = last_message.content.strip()

    if not user_query:
        return {
            "topic": "",
            "needs_more_research": False,
            "error": "No user message found in the conversation history.",
        }

    # 2. Extract the research topic from the query.
    #    We use a simple heuristic: detect if the query is about a specific
    #    platform/product (like "PulseStack") or a general concept.
    #    For now, we use the full query as the topic since it's typically
    #    already focused. In a production system, an LLM would extract
    #    the core topic more precisely.
    topic = user_query

    # 3. Add an acknowledgment message to the conversation history so the
    #    user sees that the planner has picked up their request.
    system_message = {
        "role": "assistant",
        "content": f"🔍 Researching topic: \"{topic}\". Gathering information from web and local documents.",
    }

    # 4. Initialize the research loop — set needs_more_research to True
    #    so the researcher node is guaranteed to run at least once.
    return {
        "topic": topic,
        "messages": [system_message],
        "needs_more_research": True,
    }


def research_agent(state: ResearchState) -> ResearchState:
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

    topic : str = state.get("topic", "")
    existing_search_results : list = state.get("search_results", [])
    existing_documents : list = state.get("documents", [])


    # Build the Ollama LLM with tool calling
    llm = ChatOllama(model="qwen3.5:9b", temperature=0, num_ctx=8192)
    tools : list = [web_search, retrieve_document] # list the available tools
    llm_with_tools = llm.bind_tools(tools)

    # Build context summary of what we already know
    search_summary = ""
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
- retrieve_document(query): Search local documents for deep, specific content

Decide which tool(s) to call next. If you already have enough information,
return an empty tools list and set needs_more_research to false.

Respond in valid JSON format:
{{
  "thoughts": "brief reasoning about what to research next",
  "tools": [
    {{"name": "web_search", "query": "specific search query"}},
    {{"name": "retrieve_document", "query": "specific document query"}}
  ],
  "needs_more_research": true/false
}}

If we have sufficient information for a comprehensive answer, set needs_more_research to false
and provide an empty tools list.
"""

    try:
        # Call LLM with tool binding
        response = llm_with_tools.invoke([HumanMessage(content=prompt)])

        # Parse tool calls from the LLM response
        tool_calls = getattr(response, "tool_calls", [])

        # Execute selected tools
        search_results = list(existing_search_results)
        documents = list(existing_documents)
        sources = list(state.get("sources", []))
        new_messages = []

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            if tool_name == "web_search":
                result = web_search.invoke(tool_args)
                new_messages.append({
                    "role": "assistant",
                    "content": f"Called web_search: {tool_args.get('query', '')}",
                })
            elif tool_name == "retrieve_document":
                result = retrieve_document.invoke(tool_args)
                new_messages.append({
                    "role": "assistant",
                    "content": f"Called retrieve_document: {tool_args.get('query', '')}",
                })
            else:
                continue

            # Parse the tool result and accumulate
            try:
                data = json.loads(result)
                if "results" in data:
                    for item in data["results"]:
                        if "url" in item:
                            search_results.append(item)
                            sources.append(item.get("url", ""))
                        elif "source" in item:
                            documents.append(item)
                            sources.append(f"data/{item['source']}")
            except (json.JSONDecodeError, TypeError):
                pass

        # Determine if more research is needed
        needs_more_research = True
        if tool_calls:
            # If LLM returned tool calls, it likely wants more research
            needs_more_research = True
        else:
            # LLM returned no tool calls — it thinks we have enough info
            needs_more_research = False

        # Add a summary message
        new_messages.append({
            "role": "assistant",
            "content": f"Research update: {len(search_results)} web results, {len(documents)} documents found.",
        })

        return {
            "search_results": search_results,
            "documents": documents,
            "sources": sources,
            "messages": new_messages,
            "needs_more_research": needs_more_research,
        }

    except Exception as error:
        return {
            "search_results": existing_search_results,
            "documents": existing_documents,
            "sources": list(state.get("sources", [])),
            "error": f"Research failed: {str(error)}",
            "needs_more_research": False,
            "messages": [{"role": "assistant", "content": f"Error during research: {error}"}],
        }


def evaluator_agent(state: ResearchState) -> ResearchState:
    """
    Evaluator node — decides whether the collected research is sufficient
    to answer the user's query, or whether more research is needed.

    Responsibilities:
      1. Read the topic, search results, and documents from state.
      2. Ask the LLM to evaluate the quality and completeness of the research.
      3. Return updated state with the decision.
    """

    topic = state.get("topic", "")
    search_results = state.get("search_results", [])
    documents = state.get("documents", [])

    search_summary = ""
    if search_results:
        search_summary = "\n".join(
            f"  - {r.get('title', 'Untitled')}: {r.get('snippet', r.get('content', 'No snippet'))[:200]}"
            for r in search_results[-10:]
        )
    else:
        search_summary = "  (none)"

    doc_summary = ""
    if documents:
        doc_summary = "\n".join(
            f"  - {d.get('source', 'Unknown')} (chunk {d.get('chunk', 'N/A')}): {d.get('content', '')[:200]}"
            for d in documents[-10:]
        )
    else:
        doc_summary = "  (none)"

    prompt = f"""\
You are a research evaluator. The user wants to research: "{topic}"

Here is what has been gathered so far:

Web search results ({len(search_results)}):
{search_summary}

Local documents ({len(documents)}):
{doc_summary}

Evaluate whether the collected information is sufficient to provide a comprehensive,
well-sourced answer to the user's research topic.

Respond in valid JSON format:
{{
  "sufficient": true/false,
  "reasoning": "brief explanation of your assessment"
}}

Set "sufficient" to true only if you believe we have enough diverse and relevant
information to answer the query thoroughly. Otherwise, set it to false.
"""

    try:
        llm = ChatOllama(model="qwen3.5:9b", temperature=0, num_ctx=8192)
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content.strip()

        try:
            eval_result = json.loads(content)
            sufficient = eval_result.get("sufficient", False)
            reasoning = eval_result.get("reasoning", "Unknown")
        except (json.JSONDecodeError, KeyError):
            sufficient = False
            reasoning = "Could not parse evaluation response"

        return {
            "needs_more_research": not sufficient,
            "messages": [{
                "role": "assistant",
                "content": f"📊 Research evaluation: {'Sufficient' if sufficient else 'More research needed'} — {reasoning}"
            }],
        }

    except Exception as error:
        return {
            "error": f"Evaluation failed: {str(error)}",
            "needs_more_research": False,
            "messages": [{"role": "assistant", "content": f"Error during evaluation: {error}"}],
        }


def responder_agent(state: ResearchState) -> ResearchState:
    """
    Responder node — synthesizes all collected research into a coherent,
    well-sourced answer for the user.

    Responsibilities:
      1. Read the topic, search results, documents, and sources from state.
      2. Use the LLM to synthesize a comprehensive answer.
      3. Include source citations in the response.
    """

    topic = state.get("topic", "")
    search_results = state.get("search_results", [])
    documents = state.get("documents", [])
    sources = state.get("sources", [])

    web_section = ""
    if search_results:
        web_section = "WEB SEARCH RESULTS:\n" + "\n".join(
            f"[{i+1}] {r.get('title', 'Untitled')}\n    URL: {r.get('url', 'N/A')}\n    Snippet: {r.get('snippet', r.get('content', 'No snippet'))[:300]}\n"
            for i, r in enumerate(search_results)
        )

    doc_section = ""
    if documents:
        doc_section = "\nLOCAL DOCUMENTS:\n" + "\n".join(
            f"[{i+1}] Source: {d.get('source', 'Unknown')} (chunk {d.get('chunk', 'N/A')})\n    Content: {d.get('content', '')[:500]}\n"
            for i, d in enumerate(documents)
        )

    sources_section = ""
    if sources:
        sources_section = f"\nSOURCES ({len(sources)}):\n" + "\n".join(f"  - {s}" for s in sources)

    prompt = f"""\
You are a research assistant. The user asked: "{topic}"

You have gathered the following research:

{web_section}
{doc_section}
{sources_section}

If no research was found, acknowledge that and provide a helpful response.

Please synthesize all the collected research into a comprehensive, well-organized
answer. Your response should:

1. Start with a clear, direct answer to the user's question.
2. Organize information into logical sections with headings.
3. Cite sources using numbered references [1], [2], etc.
4. End with a "Sources" section listing all URLs and document references.
5. Note any gaps or areas where more research would be helpful.

Respond in Markdown format.
"""

    try:
        llm = ChatOllama(model="qwen3.5:9b", temperature=0.3, num_ctx=16384)
        response = llm.invoke([HumanMessage(content=prompt)])

        final_answer = response.content

        return {
            "messages": [{"role": "assistant", "content": final_answer}],
        }

    except Exception as error:
        return {
            "error": f"Response generation failed: {str(error)}",
            "messages": [{"role": "assistant", "content": f"I encountered an error while generating the final answer: {error}"}],
        }


def tools():
    """Return the list of available tools for the research agent."""
    return [web_search, retrieve_document]


def main():
    """
    Interactive CLI mode for the Research Assistant Agent.

    Usage:
        python main.py               # Interactive mode
        python main.py --demo         # Run built-in demo
    """

    # Build the LangGraph graph
    graph_builder = StateGraph(ResearchState)

    # Add nodes
    graph_builder.add_node("planner", planner_agent)
    graph_builder.add_node("researcher", research_agent)
    graph_builder.add_node("evaluator", evaluator_agent)
    graph_builder.add_node("responder", responder_agent)

    # Add edges
    graph_builder.add_edge(START, "planner")
    graph_builder.add_edge("planner", "researcher")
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

    # Compile the graph with memory checkpointer
    memory = MemorySaver()
    graph = graph_builder.compile(checkpointer=memory)

    # Parse CLI arguments
    parser = argparse.ArgumentParser(description="Research Assistant Agent")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo")
    args = parser.parse_args()

    if args.demo:
        # Demo: run with a sample query
        config = {"configurable": {"thread_id": "demo-thread"}}
        user_query = "Tell me about PulseStack's authentication and rate limiting features"
        print(f"🔍 Demo: Researching '{user_query}'\n")
        result = graph.invoke({"messages": [("user", user_query)]}, config=config)

        # Print the final answer
        for msg in result.get("messages", []):
            if msg.get("role") == "assistant":
                print(f"\n{'='*60}")
                print(f"📝 Final Answer:")
                print(f"{'='*60}")
                print(msg["content"])
                print(f"{'='*60}")
        return

    # Interactive mode
    print("=" * 60)
    print("  Research Assistant Agent — Powered by LangGraph + Ollama")
    print("  Model: qwen3.5:9b")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 60)

    thread_id = "main-thread"
    config = {"configurable": {"thread_id": thread_id}}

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
            result = graph.invoke({"messages": [("user", user_query)]}, config=config)

            # Print the final answer (last assistant message)
            for msg in result.get("messages", []):
                if msg.get("role") == "assistant":
                    content = msg["content"]
                    # Skip intermediate research messages, show only the final answer
                    if "Researching topic" in content or "Research update:" in content or "Research evaluation:" in content:
                        continue
                    print(f"\n{'='*60}")
                    print(f"📝 Answer:")
                    print(f"{'='*60}")
                    print(content)
                    print(f"{'='*60}")

        except Exception as error:
            print(f"\n❌ Error: {error}")


if __name__ == "__main__":
    main()