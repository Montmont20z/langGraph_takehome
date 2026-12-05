import json
import os
import re

from pathlib import Path
from functools import lru_cache
from typing import Any
from dotenv import load_dotenv
from tavily import TavilyClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import spmatrix  # or csr_matrix
from langchain_core.tools import tool

load_dotenv()

TOP_K : int = 5 # how many result to retrieve in doc retrieve

# tools.py is located inside src/
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

WEB_SEARCH_OUTPUT = "artifacts/web_search_output.json"
INDEX_DOC_OUTPUT= "artifacts/index_output.json"
DOC_SEARCH_OUTPUT = "artifacts/doc_search_output.json"

@tool
def web_search(query: str) -> str:
    """
    Search the internet for relevant research information. 

    Returns search results containing titles, URLs,
    content snippets, and relevance scores.
    """
    # use tavily search 

    # validation
    if not query.strip():
        return json.dumps({"error": "search query cannot be empty"})

    api_key : str|None = os.getenv("TAVILY_API_KEY")

    if not api_key:
        return json.dumps({"error": "TAVILY_API_KEY is not configured."})

    try:
        client = TavilyClient(api_key=api_key)

        response = client.search(
            query=query,
            search_depth="basic", # basic search for now
            max_results=5,
            include_answer=False,
            include_raw_content=False,
        )

        sources = []

        for result in response.get("results", []):
            sources.append({
                "title": result.get("title"),
                "url": result.get("url"),
                "content": result.get("content"),
                "score": result.get("score"),
                "published_date": result.get("published_date"),
            })

        output_path = Path(WEB_SEARCH_OUTPUT)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(WEB_SEARCH_OUTPUT, "w", encoding="utf-8") as file:
            json.dump(sources, file, indent=2, ensure_ascii=False)

        return json.dumps(
            {
                "query": query,
                "source_type": "web",
                "results": sources,    
            },
            ensure_ascii=False,
            indent=2,
        )


    except Exception as error:
        return json.dumps({
            "error": "Web search failed.",
            "details": str(error),
        })

@lru_cache(maxsize=1)
def build_document_index() -> tuple[list[dict[str, Any]], TfidfVectorizer|None, spmatrix|None]:
    """
    Load local documents and build a TF-IDF index.

    The index is cached so we don't need to rebuild it
    every time the agent calls this tool.
    """

    # retrieve local document
    documents = []

    for filepath in DATA_DIR.rglob("*"):
        if filepath.suffix.lower() not in {".md", ".txt"}:
            continue

        try: 
            text = filepath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        # split document into paragraph, then chunk
        paragraphs : list = re.split(r"\n\s*\n", text)
    
        for chunk_index, paragraph in enumerate(paragraphs):
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            documents.append({
                "source": str(filepath.relative_to(DATA_DIR)),
                "chunk_index": chunk_index,
                "content": paragraph.lower(),
            })

    if not documents:
        return [], None, None

    output_path = Path(INDEX_DOC_OUTPUT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_DOC_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=2, ensure_ascii=False)


    # build the index
    corpus = [
        document["content"]
        for document in documents
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english", # filter out the, is, and, in
        ngram_range=(1,2), # group words into 1 word min, 2 word max as single token
    )
    document_vector = vectorizer.fit_transform(corpus)

    return documents, vectorizer, document_vector        


@tool
def retrieve_document(query: str) -> str:
    """
    Search local Markdown and text documents using TF-IDF.

    Returns the most relevant document chunks,
    including their source file and relevance score.
    """

    if not query.strip():
        return json.dumps({"error": "Query cannot be empty."})

    try:
        documents, vectorizer, document_vectors = build_document_index()

        if not documents or vectorizer is None or document_vectors is None:
            return json.dumps({
                "error": "No documents found in the data directory."
            })

        # Convert user query into a TF-IDF vector.
        query_vector = vectorizer.transform([query.lower()])

        if query_vector.getnnz() == 0:
            return json.dumps({
                "query": query,
                "results": [],
                "message": "No matching terms found in the document index.",
            })

        # Calculate cosine similarity against all chunks.
        scores = cosine_similarity(
            query_vector,
            document_vectors
        ).flatten()

        # Sort chunks by similarity, highest first.
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True
        )

        results = []

        for index in ranked_indices[:TOP_K]:

            score = float(scores[index])

            if score <= 0:
                continue

            document = documents[index]

            results.append({
                "source": document["source"],
                "chunk": document["chunk_index"],
                "content": document["content"],
                "score": round(score, 4),
            })

        output_path = Path(DOC_SEARCH_OUTPUT)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(DOC_SEARCH_OUTPUT, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)


        return json.dumps({
            "query": query,
            "source_type": "local_document",
            "results": results,
        }, ensure_ascii=False, indent=2)

    except Exception as error:
        return json.dumps({
            "error": "Document retrieval failed.",
            "details": str(error),
        })
        


    