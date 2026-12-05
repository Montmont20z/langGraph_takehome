"""External web search and local TF-IDF document retrieval tools."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import tool
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tavily import TavilyClient

load_dotenv()

TOP_K: int = 5

# tools.py is inside src/; the data and artifacts directories are at project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
WEB_SEARCH_OUTPUT = ARTIFACT_DIR / "web_search_output.json"
INDEX_DOC_OUTPUT = ARTIFACT_DIR / "index_output.json"
DOC_SEARCH_OUTPUT = ARTIFACT_DIR / "doc_search_output.json"


def _write_json(path: Path, value: Any) -> None:
    """Write a diagnostic artifact without failing the actual tool call."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        # Artifacts are diagnostic only; a write failure should not discard
        # otherwise successful search/retrieval results.
        pass


@tool
def web_search(query: str) -> str:
    """Search the web with Tavily and return titles, URLs, snippets and scores."""
    query = query.strip()
    if not query:
        return json.dumps({"error": "Search query cannot be empty."})

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return json.dumps({"error": "TAVILY_API_KEY is not configured."})

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=5,
            include_answer=False,
            include_raw_content=False,
        )

        results = []
        for item in response.get("results", []):
            results.append(
                {
                    "title": item.get("title") or "Untitled",
                    "url": item.get("url"),
                    "snippet": item.get("content") or "",
                    "score": item.get("score"),
                    "published_date": item.get("published_date"),
                }
            )

        payload = {
            "query": query,
            "source_type": "web",
            "results": results,
        }
        _write_json(WEB_SEARCH_OUTPUT, payload)
        return json.dumps(payload, ensure_ascii=False)

    except Exception as error:
        return json.dumps(
            {
                "error": "Web search failed.",
                "details": str(error),
            },
            ensure_ascii=False,
        )


@lru_cache(maxsize=1)
def build_document_index() -> tuple[
    list[dict[str, Any]], TfidfVectorizer | None, spmatrix | None
]:
    """Load Markdown/text files and build a cached TF-IDF index.

    The cache is process-local. Restart the application after changing the
    local knowledge base, or call build_document_index.cache_clear().
    """
    documents: list[dict[str, Any]] = []

    if not DATA_DIR.exists():
        return [], None, None

    for filepath in sorted(DATA_DIR.rglob("*")):
        if not filepath.is_file() or filepath.suffix.lower() not in {".md", ".txt"}:
            continue

        try:
            text = filepath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        # Split on blank lines. Keep original casing for readable evidence;
        # TfidfVectorizer lowercases text by default when constructing vectors.
        paragraphs = re.split(r"\n\s*\n", text)
        for chunk_index, paragraph in enumerate(paragraphs):
            content = paragraph.strip()
            if not content:
                continue

            documents.append(
                {
                    "source": str(filepath.relative_to(DATA_DIR)),
                    "chunk_index": chunk_index,
                    "content": content,
                }
            )

    if not documents:
        return [], None, None

    vectorizer = TfidfVectorizer(
        stop_words="english", # filter out the, is, and, in
        ngram_range=(1, 2),  # group words into 1 word min, 2 word max as single token
    )

    try:
        document_vectors = vectorizer.fit_transform(
            [document["content"] for document in documents]
        )
    except ValueError:
        # For example, every chunk may be empty after tokenization/stop-word
        # filtering. Treat that as an empty index rather than crashing a tool.
        return [], None, None

    _write_json(INDEX_DOC_OUTPUT, documents)
    return documents, vectorizer, document_vectors


@tool
def retrieve_document(query: str) -> str:
    """Retrieve the most relevant chunks from local Markdown/text files using TF-IDF."""
    query = query.strip()
    if not query:
        return json.dumps({"error": "Query cannot be empty."})

    try:
        documents, vectorizer, document_vectors = build_document_index()
        if not documents or vectorizer is None or document_vectors is None:
            return json.dumps(
                {"error": "No indexable documents found in the data directory."}
            )

        query_vector = vectorizer.transform([query])
        if query_vector.getnnz() == 0:
            return json.dumps(
                {
                    "query": query,
                    "source_type": "local_document",
                    "results": [],
                    "message": "No matching terms found in the document index.",
                },
                ensure_ascii=False,
            )

        scores = cosine_similarity(query_vector, document_vectors).flatten()
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results = []
        for index in ranked_indices[:TOP_K]:
            score = float(scores[index])
            if score <= 0:
                continue

            document = documents[index]
            results.append(
                {
                    "source": document["source"],
                    "chunk": document["chunk_index"],
                    "content": document["content"],
                    "score": round(score, 4),
                }
            )

        payload = {
            "query": query,
            "source_type": "local_document",
            "results": results,
        }
        _write_json(DOC_SEARCH_OUTPUT, payload)
        return json.dumps(payload, ensure_ascii=False)

    except Exception as error:
        return json.dumps(
            {
                "error": "Document retrieval failed.",
                "details": str(error),
            },
            ensure_ascii=False,
        )


