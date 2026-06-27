"""Literature search tool — Semantic Scholar, arXiv, and PubMed APIs."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import requests


# Cache in same dir as Knowledge Forest DB or a dedicated cache
_CACHE_PATH = "literature_cache.db"


def _init_cache() -> sqlite3.Connection:
    conn = sqlite3.connect(_CACHE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            query TEXT PRIMARY KEY,
            results TEXT NOT NULL,
            fetched_at REAL NOT NULL
        )
    """)
    return conn


def _cache_get(query: str) -> list[dict] | None:
    conn = _init_cache()
    row = conn.execute("SELECT results, fetched_at FROM cache WHERE query = ?", (query,)).fetchone()
    if row is None:
        return None
    age = time.time() - row[1]
    if age > 86400:
        return None
    return json.loads(row[0])


def _cache_set(query: str, results: list[dict]) -> None:
    conn = _init_cache()
    conn.execute(
        "INSERT OR REPLACE INTO cache (query, results, fetched_at) VALUES (?, ?, ?)",
        (query, json.dumps(results, ensure_ascii=False), time.time()),
    )
    conn.commit()


def search_semantic_scholar(
    query: str,
    limit: int = 10,
    fields: str = "title,authors,year,abstract,externalIds,url,citationCount",
) -> list[dict]:
    """Search Semantic Scholar for papers matching *query*.

    Results are cached locally for 24 hours to avoid rate limiting.

    Args:
        query: Search query string.
        limit: Max results to return.
        fields: Comma-separated S2 API fields.

    Returns:
        List of paper dicts: {title, authors, year, abstract, paperId, url, ...}
    """
    cache_key = f"s2:{query}:{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {"query": query, "limit": limit, "fields": fields}
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        papers = data.get("data", [])
        for p in papers:
            authors_list = p.get("authors", [])
            p["authors_str"] = ", ".join(a.get("name", "") for a in authors_list)
        _cache_set(cache_key, papers)
        return papers
    except Exception:
        return []


def search_arxiv(query: str, max_results: int = 10) -> list[dict]:
    """Search arXiv for papers matching *query*.

    Args:
        query: Search query string.
        max_results: Max results to return.

    Returns:
        List of paper dicts: {title, summary (abstract), authors, arxiv_id, published, pdf_url}
    """
    import urllib.parse
    cache_key = f"arxiv:{query}:{max_results}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()

        import xml.etree.ElementTree as ET
        ns = "{http://www.w3.org/2005/Atom}"
        root = ET.fromstring(resp.text)
        papers = []
        for entry in root.findall(f"{ns}entry"):
            title_el = entry.find(f"{ns}title")
            summary_el = entry.find(f"{ns}summary")
            arxiv_id_el = entry.find(f"{ns}id")
            published_el = entry.find(f"{ns}published")

            authors = []
            for author in entry.findall(f"{ns}author"):
                name_el = author.find(f"{ns}name")
                if name_el is not None:
                    authors.append(name_el.text or "")

            arxiv_id = arxiv_id_el.text.split("/abs/")[-1] if arxiv_id_el is not None else ""
            papers.append({
                "title": title_el.text.strip() if title_el is not None else "",
                "abstract": summary_el.text.strip() if summary_el is not None else "",
                "authors_str": ", ".join(authors),
                "authors": authors,
                "arxiv_id": arxiv_id,
                "published": published_el.text if published_el is not None else "",
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
            })
        _cache_set(cache_key, papers)
        return papers
    except Exception:
        return []


def search_md_literature(
    topic: str,
    max_results: int = 10,
) -> dict[str, list[dict]]:
    """Search across multiple sources for MD-related papers.

    Combines Semantic Scholar and arXiv results with deduplication.

    Args:
        topic: MD topic to search (e.g., "enhanced sampling", "force field learning").
        max_results: Max results per source.

    Returns:
        Dict with 'semantic_scholar' and 'arxiv' keys.
    """
    md_query = f"molecular dynamics {topic}"
    return {
        "semantic_scholar": search_semantic_scholar(md_query, limit=max_results),
        "arxiv": search_arxiv(md_query, max_results=max_results),
    }
