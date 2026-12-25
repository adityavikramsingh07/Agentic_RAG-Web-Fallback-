# Agentic RAG with Web Fallback

[![Tests](https://github.com/adityavikramsingh07/Agentic_RAG-Web-Fallback-/actions/workflows/tests.yml/badge.svg)](https://github.com/adityavikramsingh07/Agentic_RAG-Web-Fallback-/actions/workflows/tests.yml)

Ask questions about your PDF, text and Markdown files. If the files do not hold the answer, the app searches the web by itself. Every answer shows its sources and the steps behind it.

![An answer from the sample document, with its source and steps](docs/app.png)

## Start it

You need Python 3.10 or newer. **No key and no model are needed for the first try.**

```bash
git clone https://github.com/adityavikramsingh07/Agentic_RAG-Web-Fallback-.git
cd Agentic_RAG-Web-Fallback-
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Or in the terminal:

```bash
python -m agentic_rag "How long can I keep a book?"
python -m agentic_rag "What is the notice period?" --file contract.pdf
```

## How it works

The workflow is a [LangGraph](https://langchain-ai.github.io/langgraph/) graph with five steps:

```mermaid
flowchart LR
    Q([Question]) --> S[Search the<br>documents]
    S --> J{Enough to<br>answer?}
    J -- yes --> A[Write the<br>answer]
    J -- no --> W[Search<br>the web]
    W --> A
    A --> C[Check the<br>sources]
    C --> R([Answer])
```

| Step | With a model | Without a model |
|---|---|---|
| Enough to answer? | The model reads the passages and says yes or no | The best passage must cover 60% of the question. Rare words count more |
| Write the answer | The model writes it and numbers its sources | The best one to three sentences are quoted |
| Check the sources | Source numbers that do not exist are removed. An answer without a source gets a warning | The same |

If the model or the web search fails, the app does not stop. It uses the simple way and says so in the steps.

## Add a model

| You want | Do this |
|---|---|
| A free model on your computer | Install [Ollama](https://ollama.com), run `ollama pull llama3.2`. The app finds it by itself |
| A model online | Copy `.env.example` to `.env`. Set `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY` of any service with an OpenAI-style API |

## Better search

| Part | Default | Upgrade |
|---|---|---|
| Web search | Wikipedia, no key | Set `TAVILY_API_KEY` or `SERPER_API_KEY` in `.env` for the whole web |
| Document search | Words (BM25, written in this project) | `pip install fastembed` adds a switch for search by meaning. Both rankings are then joined |

## Files

```
app.py                    the web page
agentic_rag/
  documents.py            reads files and cuts them into passages
  index.py                BM25 and vector search
  web.py                  Tavily, Serper and Wikipedia
  llm.py                  talks to the model
  graph.py                the five steps
samples/library-guide.md  invented sample document
tests/                    run them with: python -m pytest
```

## Limits

- Without a model, the answer is a quote. It cannot sum up or compare.
- Scanned PDFs have no text, so they must go through OCR first.
- The index lives in memory and is built again for new files. That is fine for a few hundred pages, not for a big archive.
- A model can still be wrong. Open the sources for anything important.

## Credits

This started from the [agentic_rag](https://github.com/patchy631/ai-engineering-hub/tree/main/agentic_rag) example in **AI Engineering Hub by patchy631** (MIT License), which uses CrewAI agents. The idea "documents first, then the web" comes from there.

I rebuilt it with LangGraph, because the original lets the model decide when to search the web, and here that decision is a step that can be seen and tested. Offline mode, source checks, own search index, the page and the tests are new.

Aditya Singh · [GitHub](https://github.com/adityavikramsingh07) · adityavsingh95@gmail.com · [MIT License](LICENSE)
