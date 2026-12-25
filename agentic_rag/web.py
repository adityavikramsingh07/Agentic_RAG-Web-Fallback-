"""Web search. Uses Tavily or Serper if there is a key, and Wikipedia if there is none."""

import os
import re
from collections.abc import Callable

import httpx

from .documents import Passage
from .text import terms

WebSearch = Callable[[str], list[Passage]]

HEADERS = {"User-Agent": "agentic-rag-demo/1.0 (https://github.com/adityavikramsingh07)"}
TIMEOUT = 15.0
LIMIT = 4


class WebSearchError(RuntimeError):
    """The search did not work. The message is safe to show to the user."""


def _send(method: str, url: str, **options) -> dict:
    try:
        response = httpx.request(method, url, timeout=TIMEOUT, **options)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        code = error.response.status_code
        hint = " Check your key." if code in (401, 403) else ""
        raise WebSearchError(f"The web search answered with error {code}.{hint}") from error
    except (httpx.HTTPError, ValueError) as error:
        raise WebSearchError("The web search could not be reached.") from error


def _passages(rows: list[tuple[str, str, str]]) -> list[Passage]:
    # Only real web addresses become links in the app.
    return [
        Passage(text.strip()[:2000], title.strip() or url, url, "web")
        for title, url, text in rows
        if text.strip() and url.startswith(("https://", "http://"))
    ]


def tavily(question: str) -> list[Passage]:
    data = _send(
        "POST",
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
        json={"query": question, "max_results": LIMIT},
    )
    return _passages([(r.get("title", ""), r.get("url", ""), r.get("content", "")) for r in data.get("results", [])])


def serper(question: str) -> list[Passage]:
    data = _send(
        "POST",
        "https://google.serper.dev/search",
        headers={"X-API-KEY": os.environ["SERPER_API_KEY"]},
        json={"q": question, "num": LIMIT},
    )
    return _passages([(r.get("title", ""), r.get("link", ""), r.get("snippet", "")) for r in data.get("organic", [])])


def wikipedia(question: str) -> list[Passage]:
    # Wikipedia matches words, so "what is the" would only bring in unrelated pages.
    words = [word for word in re.findall(r"[\w-]+", question) if terms(word)]
    data = _send(
        "GET",
        "https://en.wikipedia.org/w/api.php",
        headers=HEADERS,
        params={
            "action": "query", "format": "json", "formatversion": 2,
            "generator": "search", "gsrsearch": " ".join(words) or question, "gsrlimit": LIMIT,
            "prop": "extracts|info", "inprop": "url", "exintro": 1, "explaintext": 1, "exlimit": "max",
        },
    )
    pages = sorted(data.get("query", {}).get("pages", []), key=lambda page: page.get("index", 99))
    return _passages([(p.get("title", ""), p.get("fullurl", ""), p.get("extract", "")) for p in pages])


def choose_web_search() -> tuple[str, WebSearch]:
    """The name of the search service in use, and the function that calls it."""
    if os.getenv("TAVILY_API_KEY"):
        return "Tavily", tavily
    if os.getenv("SERPER_API_KEY"):
        return "Google (Serper)", serper
    return "Wikipedia", wikipedia
