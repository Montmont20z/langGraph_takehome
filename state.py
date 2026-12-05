"""
State definition for the Research Assistant Agent.

Uses LangGraph's TypedDict pattern with Annotated fields and reduction operators
to manage conversation history, research data, and control flow flags.
"""

from typing import TypedDict, Annotated, List, Optional
from langgraph.graph.message import add_messages
from operator import add


class ResearchState(TypedDict):
    """
    Shared state for the research agent graph.

    Each field uses an annotation that tells LangGraph how to merge updates:
      - add_messages: Appends new messages to the conversation history
      - operator.add: Concatenates lists (search results, documents, sources)
      - No annotation: Overwrites with the latest value (topic, error, needs_more_research)
    """

    # ── Conversation History ──────────────────────────────────────
    # Messages accumulate via the add_messages reducer (LangGraph utility).
    # This enables multi-turn conversation state persistence.
    messages: Annotated[list, add_messages]

    # ── Research Topic ────────────────────────────────────────────
    # Overwritten each turn with the current topic being researched.
    topic: str

    # ── Search Results ────────────────────────────────────────────
    # Accumulated list of search result dicts: {"title", "url", "snippet"}
    search_results: Annotated[list, add]

    # ── Retrieved Documents ───────────────────────────────────────
    # Accumulated list of document dicts: {"title", "url", "content"}
    documents: Annotated[list, add]

    # ── Sources ───────────────────────────────────────────────────
    # Accumulated list of source reference strings for answer citations.
    sources: Annotated[list, add]

    # ── Control Flow ──────────────────────────────────────────────
    # Flag set by the researcher node to indicate whether more research
    # is needed. Used in a conditional edge to loop back or proceed.
    needs_more_research: bool

    # ── Error Handling ────────────────────────────────────────────
    # Captures any error messages so the agent can respond gracefully
    # instead of crashing the graph.
    error: Optional[str]
