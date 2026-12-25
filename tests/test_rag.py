import os
from pathlib import Path

import httpx
import pytest

from agentic_rag import llm, web
from agentic_rag.documents import DocumentError, Passage, load_document, split_text
from agentic_rag.graph import NOT_FOUND, ask
from agentic_rag.index import Index, fastembed_embedder
from agentic_rag.llm import ChatModel, ModelError, choose_model
from agentic_rag.web import WebSearchError

SAMPLE = Path(__file__).parent.parent / "samples" / "library-guide.md"
PRESS = Passage(
    "Johannes Gutenberg invented the movable-type printing press around 1440.",
    "Printing press", "https://en.wikipedia.org/wiki/Printing_press", "web",
)


@pytest.fixture(scope="module")
def index() -> Index:
    return Index(load_document(SAMPLE.name, SAMPLE.read_bytes()))


def fake_web(question: str) -> list[Passage]:
    return [PRESS]


def no_web(question: str) -> list[Passage]:
    raise AssertionError("the web must not be searched")


def make_pdf(pages: list[str]) -> bytes:
    """A tiny PDF written by hand, so the tests need no extra package."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET" if text else ""
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    body, offsets = "%PDF-1.4\n", []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    start = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    body += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF"
    return body.encode("latin-1")


# ---------- reading files ----------


def test_split_keeps_every_word_and_the_size_limit():
    text = " ".join(f"word{i}" for i in range(2000))
    pieces = split_text(text, size=300, overlap=60)
    assert all(len(piece) <= 300 for piece in pieces)
    assert {word for piece in pieces for word in piece.split()} == set(text.split())


def test_split_ends_even_without_spaces():
    assert "".join(split_text("x" * 1000, size=100, overlap=0)) == "x" * 1000


def test_pdf_passages_know_their_page():
    passages = load_document("two.pdf", make_pdf(["First page about cats", "Second page about dogs"]))
    assert [(p.place, p.text) for p in passages] == [
        ("page 1", "First page about cats"), ("page 2", "Second page about dogs"),
    ]


def test_markdown_headings_start_a_new_passage():
    passages = load_document("notes.md", b"# Cats\nThey sleep.\n\n## Dogs\nThey bark. #1 pet")
    assert [p.text for p in passages] == ["# Cats\nThey sleep.", "## Dogs\nThey bark. #1 pet"]


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("scan.pdf", make_pdf([""]), "OCR"),
        ("broken.pdf", b"not a pdf", "not a readable PDF"),
        ("empty.txt", b"  ", "no text"),
        ("photo.png", b"x", "only pdf"),
    ],
)
def test_bad_files_get_a_clear_message(name, data, message):
    with pytest.raises(DocumentError, match=message):
        load_document(name, data)


# ---------- answers without a model ----------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How long can I keep a book?", "28 days"),
        ("What does colour printing cost?", "40 cents"),
        ("Is the library open on Sundays?", "closed on Sundays"),
        ("How many study rooms are there?", "five study rooms"),
        ("What happens if I lose my card?", "3 euros"),
        ("What is the late fee for a book?", "20 cents per day"),
    ],
)
def test_answers_from_the_document_without_the_web(index, question, expected):
    result = ask(question, index, web_search=no_web)
    assert expected in result["answer"]
    assert result["sources"][0][1].origin == "document"
    assert result["checked"]


@pytest.mark.parametrize(
    "question", ["Who invented the printing press?", "What is the capital of Australia?", "How do vaccines work?"]
)
def test_goes_to_the_web_when_the_document_is_not_enough(index, question):
    searched = []
    ask(question, index, web_search=lambda q: searched.append(q) or [PRESS])
    assert searched == [question]


def test_web_answer_names_the_page(index):
    result = ask("Who invented the printing press?", index, web_search=fake_web)
    assert "Gutenberg" in result["answer"]
    assert result["sources"] == [(1, PRESS)]


def test_says_so_when_nothing_is_found(index):
    result = ask("Who invented the printing press?", index)
    assert result["answer"] == NOT_FOUND
    assert result["sources"] == []


def test_web_failure_does_not_crash(index):
    def broken(question):
        raise WebSearchError("The web search could not be reached.")

    result = ask("Who invented the printing press?", index, web_search=broken)
    assert result["answer"] == NOT_FOUND
    assert "The web search could not be reached." in result["steps"]


def test_works_without_any_document():
    result = ask("Who invented the printing press?", Index([]), web_search=fake_web)
    assert "Gutenberg" in result["answer"]


# ---------- answers with a model ----------


class FakeModel:
    def __init__(self, enough: str, answer: str):
        self.replies = [enough, answer]
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.replies[len(self.calls) - 1]


def test_model_decides_between_document_and_web(index):
    model = FakeModel("Yes.", "28 days [1]")
    result = ask("How long can I keep a book?", index, model, no_web)
    assert result["answer"] == "28 days [1]"

    model = FakeModel("no", "Gutenberg [1]")
    result = ask("How long can I keep a book?", index, model, fake_web)
    assert result["sources"] == [(1, PRESS)]
    assert "Gutenberg invented" in model.calls[1][1]


def test_invented_source_numbers_are_removed(index):
    result = ask("How long can I keep a book?", index, FakeModel("yes", "28 days [1] [9]"), no_web)
    assert result["answer"] == "28 days [1]"
    assert [number for number, _ in result["sources"]] == [1]


def test_answer_without_a_source_gets_a_warning(index):
    result = ask("How long can I keep a book?", index, FakeModel("yes", "About a month."), no_web)
    assert result["checked"] is False


def test_model_failure_falls_back_to_quotes(index):
    def broken(system, user):
        raise ModelError("The model could not be reached.")

    result = ask("How long can I keep a book?", index, broken, no_web)
    assert "28 days" in result["answer"]


# ---------- search by meaning ----------


def test_embeddings_find_other_words():
    passages = [Passage(text, "t", "text", "document") for text in ("The car is red.", "The soup is hot.")]

    def embed(texts):
        return [[1.0, 0.0] if "car" in t or "vehicle" in t else [0.0, 1.0] for t in texts]

    assert Index(passages).search("Which vehicle?") == []
    assert Index(passages, embed).search("Which vehicle?")[0].text == "The car is red."


def test_real_embedding_model():
    pytest.importorskip("fastembed", reason="optional package")
    passages = [
        Passage(text, "t", "text", "document")
        for text in ("Bring your umbrella, showers are expected.", "The invoice must be paid in ten days.")
    ]
    index = Index(passages, fastembed_embedder())
    assert index.search("Will it rain?")[0].text.startswith("Bring your umbrella")


# ---------- the services ----------


def fake_http(monkeypatch, handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "request", client.request)
    monkeypatch.setattr(httpx, "post", client.post)
    monkeypatch.setattr(httpx, "get", client.get)


def test_wikipedia_keeps_the_order_and_drops_empty_pages(monkeypatch):
    def handler(request):
        assert request.url.params["gsrsearch"] == "invented printing press"
        pages = [
            {"title": "B", "index": 2, "fullurl": "https://b", "extract": "second"},
            {"title": "A", "index": 1, "fullurl": "https://a", "extract": "first"},
            {"title": "C", "index": 3, "fullurl": "https://c", "extract": ""},
        ]
        return httpx.Response(200, json={"query": {"pages": pages}})

    fake_http(monkeypatch, handler)
    assert [p.title for p in web.wikipedia("Who invented the printing press?")] == ["A", "B"]


@pytest.mark.skipif("LIVE_TESTS" not in os.environ, reason="needs the internet")
def test_real_wikipedia():
    pages = web.wikipedia("Who invented the printing press?")
    assert any("Gutenberg" in page.text for page in pages)
    assert all(page.place.startswith("https://en.wikipedia.org/") for page in pages)


def test_search_service_depends_on_the_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    assert web.choose_web_search()[0] == "Wikipedia"
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    assert web.choose_web_search()[0] == "Tavily"

    def handler(request):
        assert request.headers["authorization"] == "Bearer test"
        rows = [{"title": "T", "url": "https://t", "content": "text"}, {"title": "X", "url": "javascript:x", "content": "x"}]
        return httpx.Response(200, json={"results": rows})

    fake_http(monkeypatch, handler)
    assert [p.place for p in web.tavily("q")] == ["https://t"]


def test_wrong_key_gives_a_helpful_message(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "wrong")
    fake_http(monkeypatch, lambda request: httpx.Response(403))
    with pytest.raises(WebSearchError, match="Check your key"):
        web.serper("q")


def test_chat_model_removes_the_thinking_text(monkeypatch):
    reply = {"choices": [{"message": {"content": "<think>hmm\nhmm</think>\n\nyes"}}]}
    fake_http(monkeypatch, lambda request: httpx.Response(200, json=reply))
    assert ChatModel("http://localhost/v1", "m")("system", "user") == "yes"


def test_model_choice(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    fake_http(monkeypatch, lambda request: httpx.Response(200, json={"data": [{"id": "nomic-embed-text"}, {"id": "llama3.2"}]}))
    assert choose_model() == ChatModel(llm.OLLAMA_URL, "llama3.2")

    def refuse(request):
        raise httpx.ConnectError("no")

    fake_http(monkeypatch, refuse)
    assert choose_model() is None
    monkeypatch.setenv("LLM_MODEL", "my-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://models.example/v1")
    assert choose_model().base_url == "https://models.example/v1"


# ---------- the web page ----------


def test_app_answers_an_example(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def refuse(request):
        raise httpx.ConnectError("no")

    fake_http(monkeypatch, refuse)
    app = AppTest.from_file(str(SAMPLE.parent.parent / "app.py"), default_timeout=30).run()
    assert not app.exception
    [example] = [button for button in app.button if button.label == "How long can I keep a book?"]
    example.click().run()
    assert not app.exception
    assert any("28 days" in block.value for block in app.markdown)
