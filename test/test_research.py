"""Tests for the research_agent node."""

import json
import pytest
from unittest.mock import patch, MagicMock
from main import research_agent
from langchain_core.messages import AIMessage


def make_state(**overrides) -> dict:
    """Helper to build a minimal ResearchState dict."""
    state = {
        "messages": [],
        "topic": "",
        "search_results": [],
        "documents": [],
        "sources": [],
        "needs_more_research": False,
        "error": None,
    }
    state.update(overrides)
    return state


class MockToolCall:
    """Mock tool call from LLM response (dict-like for subscript access)."""
    def __init__(self, name: str, args: dict):
        self.name = name
        self.args = args
        self._data = {"name": name, "args": args}

    def __getitem__(self, key):
        return self._data[key]


class MockLLMResponse:
    """Mock LLM response with tool calls."""
    def __init__(self, tool_calls: list = None):
        self.tool_calls = tool_calls or []


class TestResearchAgent:
    """Tests for research_agent behavior."""

    def _make_mock_llm(self, tool_calls: list = None, raise_error: bool = False):
        """Create a mock LLM that returns the specified tool calls."""
        mock_llm_instance = MagicMock()
        mock_bind = MagicMock()
        mock_bind.invoke.return_value = MockLLMResponse(tool_calls)
        mock_llm_instance.bind_tools.return_value = mock_bind
        if raise_error:
            mock_bind.invoke.side_effect = Exception("Ollama connection failed")
        return mock_llm_instance, mock_bind

    def test_calls_web_search_tool(self):
        """Researcher calls web_search when LLM decides to use it."""
        tool_calls = [MockToolCall("web_search", {"query": "PulseStack auth API"})]
        mock_llm, mock_bind = self._make_mock_llm(tool_calls)
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="Tell me about PulseStack authentication")
            result = research_agent(state)
        assert result["needs_more_research"] is True
        assert len(result["messages"]) >= 1

    def test_calls_retrieve_document_tool(self):
        """Researcher calls retrieve_document when LLM decides to use it."""
        tool_calls = [MockToolCall("retrieve_document", {"query": "rate limits"})]
        mock_llm, mock_bind = self._make_mock_llm(tool_calls)
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="What are the rate limits?")
            result = research_agent(state)
        assert result["needs_more_research"] is True

    def test_calls_both_tools(self):
        """Researcher can call both tools when LLM decides to use both."""
        mock_web = MagicMock()
        mock_web.invoke.return_value = json.dumps({
            "query": "PulseStack features",
            "source_type": "web",
            "results": [{"title": "F1", "url": "http://f.com", "content": "c", "score": 0.9}],
        })
        mock_doc = MagicMock()
        mock_doc.invoke.return_value = json.dumps({
            "query": "pricing plans",
            "source_type": "local_document",
            "results": [{"source": "pricing.md", "chunk": 0, "content": "c", "score": 0.8}],
        })
        tool_calls = [
            MockToolCall("web_search", {"query": "PulseStack features"}),
            MockToolCall("retrieve_document", {"query": "pricing plans"}),
        ]
        mock_llm, mock_bind = self._make_mock_llm(tool_calls)
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            with patch("src.tools.web_search", mock_web):
                with patch("src.tools.retrieve_document", mock_doc):
                    state = make_state(topic="Tell me about PulseStack pricing")
                    result = research_agent(state)
        assert result["needs_more_research"] is True
        assert mock_web.invoke.call_count == 1
        assert mock_doc.invoke.call_count == 1

    def test_no_tool_calls_means_sufficient_info(self):
        """When LLM returns no tool calls, needs_more_research is False."""
        mock_llm, mock_bind = self._make_mock_llm(tool_calls=[])
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(
                topic="PulseStack",
                search_results=[{"title": "Result 1", "url": "http://example.com"}],
                documents=[{"source": "doc.md", "content": "relevant info"}],
            )
            result = research_agent(state)
        assert result["needs_more_research"] is False

    def test_error_handling(self):
        """Researcher handles LLM errors gracefully."""
        mock_llm, mock_bind = self._make_mock_llm(raise_error=True)
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="test topic")
            result = research_agent(state)
        assert "error" in result
        assert "Research failed" in result["error"]
        assert result["needs_more_research"] is False

    def test_accumulates_existing_results(self):
        """Researcher preserves existing results and adds new ones."""
        mock_retrieve = MagicMock()
        mock_retrieve.invoke.return_value = json.dumps({
            "query": "new query",
            "source_type": "local_document",
            "results": [{"source": "new_doc.md", "chunk": 1, "content": "new", "score": 0.8}],
        })
        tool_calls = [MockToolCall("retrieve_document", {"query": "new query"})]
        mock_llm, mock_bind = self._make_mock_llm(tool_calls)
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            with patch("src.tools.retrieve_document", mock_retrieve):
                existing = {"source": "old.md", "chunk": 0, "content": "old", "score": 0.7}
                state = make_state(topic="test topic", documents=[existing])
                result = research_agent(state)
                assert len(result["documents"]) == 2
                assert any(d["source"] == "old.md" for d in result["documents"])
                assert any(d["source"] == "new_doc.md" for d in result["documents"])

    def test_all_expected_keys_present(self):
        """Researcher returns all expected state keys."""
        mock_llm, mock_bind = self._make_mock_llm(tool_calls=[])
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="test topic")
            result = research_agent(state)
        assert "search_results" in result
        assert "documents" in result
        assert "sources" in result
        assert "messages" in result
        assert "needs_more_research" in result
