"""Tests for the evaluator_agent and responder_agent nodes."""

import json
import pytest
from unittest.mock import patch, MagicMock
from main import evaluator_agent, responder_agent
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


class MockLLMResponse:
    """Mock LLM response with content."""
    def __init__(self, content: str):
        self.content = content


class TestEvaluatorAgent:
    """Tests for evaluator_agent behavior."""

    def test_sufficient_research(self):
        """Evaluator returns sufficient=True when enough research exists."""
        mock_response = MockLLMResponse(json.dumps({
            "sufficient": True,
            "reasoning": "We have enough information"
        }))
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(
                topic="PulseStack",
                search_results=[{"title": "Result 1", "url": "http://example.com", "content": "relevant info"}],
                documents=[{"source": "doc.md", "content": "relevant info"}],
            )
            result = evaluator_agent(state)
        assert result["needs_more_research"] is False
        assert "Research evaluation" in result["messages"][0]["content"]

    def test_insufficient_research(self):
        """Evaluator returns sufficient=False when more research is needed."""
        mock_response = MockLLMResponse(json.dumps({
            "sufficient": False,
            "reasoning": "Need more information about pricing"
        }))
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="PulseStack pricing")
            result = evaluator_agent(state)
        assert result["needs_more_research"] is True

    def test_empty_research(self):
        """Evaluator handles empty research results."""
        mock_response = MockLLMResponse(json.dumps({
            "sufficient": False,
            "reasoning": "No research has been gathered yet"
        }))
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="test topic")
            result = evaluator_agent(state)
        assert result["needs_more_research"] is True

    def test_json_parsing_failure(self):
        """Evaluator handles invalid JSON gracefully."""
        mock_response = MockLLMResponse("Not valid JSON at all")
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="test topic")
            result = evaluator_agent(state)
        assert result["needs_more_research"] is True

    def test_error_handling(self):
        """Evaluator handles LLM errors gracefully."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("Ollama connection failed")
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="test topic")
            result = evaluator_agent(state)
        assert "error" in result
        assert "Evaluation failed" in result["error"]
        assert result["needs_more_research"] is False


class TestResponderAgent:
    """Tests for responder_agent behavior."""

    def test_synthesizes_answer(self):
        """Responder generates a final answer from collected research."""
        mock_response = MockLLMResponse("# PulseStack Overview\n\nPulseStack is a platform...")
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(
                topic="Tell me about PulseStack",
                search_results=[{"title": "F1", "url": "http://f.com", "snippet": "info", "content": "info"}],
                documents=[{"source": "doc.md", "chunk": 0, "content": "content"}],
                sources=["http://f.com", "data/doc.md"],
            )
            result = responder_agent(state)
        assert len(result["messages"]) == 1
        assert result["messages"][0]["role"] == "assistant"
        assert "PulseStack Overview" in result["messages"][0]["content"]

    def test_no_research_produces_helpful_response(self):
        """Responder handles case with no research gathered."""
        mock_response = MockLLMResponse("I couldn't find specific information about this topic.")
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="obscure topic xyz")
            result = responder_agent(state)
        assert len(result["messages"]) == 1
        assert result["messages"][0]["role"] == "assistant"

    def test_error_handling(self):
        """Responder handles LLM errors gracefully."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("Ollama timeout")
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="test topic")
            result = responder_agent(state)
        assert "error" in result
        assert "Response generation failed" in result["error"]
        assert "messages" in result
        assert result["messages"][0]["role"] == "assistant"

    def test_all_expected_keys_present(self):
        """Responder returns all expected state keys."""
        mock_response = MockLLMResponse("Final answer here")
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        with patch("langchain_ollama.ChatOllama", return_value=mock_llm):
            state = make_state(topic="test topic")
            result = responder_agent(state)
        assert "messages" in result
