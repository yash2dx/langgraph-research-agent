import re
from typing import List, Union

import requests
from langchain_core.tools import tool
from serpapi import GoogleSearch

from app.config import get_embeddings, get_pinecone_index, settings

ABSTRACT_PATTERN = re.compile(
    r'<blockquote class="abstract mathjax">\s*<span class="descriptor">Abstract:</span>\s*(.*?)\s*</blockquote>',
    re.DOTALL,
)


def format_rag_contexts(matches: list) -> str:
    formatted_results = []
    for match in matches:
        meta = match.get("metadata", {}) if isinstance(match, dict) else match.metadata
        formatted_results.append(
            f"Title: {meta.get('title', '')}\n"
            f"Chunk: {meta.get('chunk', '')}\n"
            f"ArXiv ID: {meta.get('arxiv_id', '')}"
        )
    return "\n---\n".join(formatted_results) if formatted_results else "No matching chunks found."


@tool("fetch_arxiv")
def fetch_arxiv(arxiv_id: str) -> str:
    """Fetches the abstract from an arXiv paper given its arXiv ID."""
    response = requests.get(f"https://arxiv.org/abs/{arxiv_id}", timeout=20)
    response.raise_for_status()
    match = ABSTRACT_PATTERN.search(response.text)
    return match.group(1).strip() if match else "Abstract not found."


@tool("web_search")
def web_search(query: str) -> str:
    """Finds general knowledge information using Google via SerpAPI."""
    search = GoogleSearch(
        {
            "engine": "google",
            "api_key": settings.serpapi_key,
            "q": query,
            "num": 5,
        }
    )
    results = search.get_dict().get("organic_results", [])
    if not results:
        return "No results found."
    return "\n---\n".join(
        "\n".join(
            [
                x.get("title", ""),
                x.get("snippet", ""),
                x.get("link", ""),
            ]
        )
        for x in results
    )


@tool("rag_search_filter")
def rag_search_filter(query: str, arxiv_id: str) -> str:
    """Searches the Pinecone arXiv knowledge base filtered by a specific arXiv ID."""
    xq = get_embeddings().embed_query(query)
    index = get_pinecone_index()
    res = index.query(
        vector=xq,
        top_k=6,
        include_metadata=True,
        filter={"arxiv_id": arxiv_id},
    )
    return format_rag_contexts(res.get("matches", []))


@tool("rag_search")
def rag_search(query: str) -> str:
    """Searches the Pinecone arXiv knowledge base for specialist AI information."""
    xq = get_embeddings().embed_query(query)
    index = get_pinecone_index()
    res = index.query(
        vector=xq,
        top_k=5,
        include_metadata=True,
    )
    return format_rag_contexts(res.get("matches", []))


@tool("final_answer")
def final_answer(
    introduction: str,
    research_steps: Union[str, List[str]],
    main_body: str,
    conclusion: str,
    sources: Union[str, List[str]],
) -> str:
    """Compiles the final structured research report."""
    steps_str = (
        "\n".join(f"- {r}" for r in research_steps)
        if isinstance(research_steps, list)
        else research_steps
    )
    sources_str = (
        "\n".join(f"- {s}" for s in sources)
        if isinstance(sources, list)
        else sources
    )
    return (
        f"{introduction}\n\n"
        f"Research Steps:\n{steps_str}\n\n"
        f"Main Body:\n{main_body}\n\n"
        f"Conclusion:\n{conclusion}\n\n"
        f"Sources:\n{sources_str}"
    )


TOOLS = [
    rag_search_filter,
    rag_search,
    fetch_arxiv,
    web_search,
    final_answer,
]

TOOL_STR_TO_FUNC = {t.name: t for t in TOOLS}
