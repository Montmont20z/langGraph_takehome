"""Tests for the planner_agent node."""

import pytest
from main import planner_agent
from langchain_core.messages import HumanMessage


def make_state(messages: list = None, **overrides) -> dict:
    """Helper to build a minimal ResearchState dict."""
    state = {
        "messages": messages or [],
        "topic": "",
        "search_results": [],
        "documents": [],
        "sources": [],
        "needs_more_research": False,
        "error": None,
    }
    state.update(overrides)
    return state


class TestPlannerAgent:
    """Tests for planner_agent behavior."""

    def test_normal_query(self):
        """Planner extracts topic, sets needs_more_research, adds acknowledgment."""
        state = make_state([HumanMessage(content="Tell me about authentication")])
        result = planner_agent(state)

        assert result["topic"] == "Tell me about authentication"
        assert result["needs_more_research"] is True
        assert len(result["messages"]) == 1
        assert "Researching topic" in result["messages"][0]["content"]

    def test_empty_messages(self):
        """Planner returns error when no messages exist."""
        state = make_state([])
        result = planner_agent(state)

        assert result["topic"] == ""
        assert result["needs_more_research"] is False
        assert "No user message" in result["error"]

    def test_empty_content_message(self):
        """Planner returns error when message has no content."""
        state = make_state([HumanMessage(content="")])
        result = planner_agent(state)

        assert result["topic"] == ""
        assert result["needs_more_research"] is False
        assert "No user message" in result["error"]

    def test_whitespace_only_message(self):
        """Planner returns error when message is only whitespace."""
        state = make_state([HumanMessage(content="   \n  ")])
        result = planner_agent(state)

        assert result["topic"] == ""
        assert result["needs_more_research"] is False
        assert "No user message" in result["error"]

    def test_multi_turn_conversation(self):
        """Planner uses the last message in a multi-turn conversation."""
        state = make_state([
            HumanMessage(content="What is PulseStack?"),
            HumanMessage(content="Tell me about authentication"),
        ])
        result = planner_agent(state)

        assert result["topic"] == "Tell me about authentication"
        assert result["needs_more_research"] is True

    def test_all_expected_keys_present(self):
        """Planner returns all keys it is responsible for setting."""
        state = make_state([HumanMessage(content="test query")])
        result = planner_agent(state)

        assert "topic" in result
        assert "messages" in result
        assert "needs_more_research" in result

