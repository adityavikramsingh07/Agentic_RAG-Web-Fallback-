"""The web page. Start it with: streamlit run app.py"""

import importlib.util
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agentic_rag.documents import FILE_TYPES, DocumentError, Passage, load_document
from agentic_rag.graph import ask
from agentic_rag.index import Index, fastembed_embedder
from agentic_rag.llm import choose_model
from agentic_rag.web import choose_web_search

SAMPLE = Path(__file__).parent / "samples" / "library-guide.md"
EXAMPLES = ["How long can I keep a book?", "What does colour printing cost?", "Who invented the printing press?"]

load_dotenv()
st.set_page_config(page_title="Ask your documents", page_icon="📚")


@st.cache_data(show_spinner="Reading the file ...")
def read_file(name: str, data: bytes) -> list[Passage]:
    return load_document(name, data)


@st.cache_resource(show_spinner="Loading the embedding model ...")
def embedder():
    return fastembed_embedder()


@st.cache_resource(show_spinner="Building the index ...", max_entries=4)
def make_index(passages: tuple[Passage, ...], semantic: bool) -> Index:
    return Index(list(passages), embedder() if semantic else None)


def show_result(result: dict) -> None:
    # A dollar sign would start a formula in Streamlit.
    st.markdown(result["answer"].replace("$", "\\$"))
    if not result["checked"]:
        st.warning("This answer names no source. Check it before you use it.")
    if result["sources"]:
        origin = result["sources"][0][1].origin
        st.caption("From the web" if origin == "web" else "From your documents")
        with st.expander(f"Sources ({len(result['sources'])})"):
            for number, source in result["sources"]:
                if source.origin == "web":
                    st.link_button(f"[{number}] {source.title}", source.place)
                else:
                    st.markdown(f"**[{number}] {source.title}, {source.place}**")
                st.text(source.text)
    with st.expander("How it got there"):
        for step in result["steps"]:
            st.text(f"• {step}")


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add files", type=list(FILE_TYPES), accept_multiple_files=True)
    passages: list[Passage] = []
    for upload in uploads:
        try:
            passages += read_file(upload.name, upload.getvalue())
        except DocumentError as error:
            st.error(str(error))
    if not uploads:
        passages = read_file(SAMPLE.name, SAMPLE.read_bytes())
        st.caption("Using the sample: a guide for library members.")
    st.caption(f"{len(passages)} passages ready")

    st.header("Settings")
    web_name, web_search = choose_web_search()
    use_web = st.toggle(f"Search the web if needed ({web_name})", value=True)
    has_fastembed = importlib.util.find_spec("fastembed") is not None
    semantic = has_fastembed and st.toggle("Search by meaning too", value=False)
    model = choose_model()
    if model:
        st.success(f"Model: {model.model}")
    else:
        st.info("No model found, so answers are quotes from the sources. The README shows how to add one.")
    if st.button("Clear chat"):
        st.session_state.chat = []

st.title("Ask your documents")
st.caption("Answers come from your files first. If they do not cover the question, the web is searched.")

chat = st.session_state.setdefault("chat", [])
question = st.chat_input("Ask a question")
if not chat and not question:
    st.write("Try one of these:")
    for example in EXAMPLES:
        if st.button(example):
            question = example

for old_question, old_result in chat:
    st.chat_message("user").text(old_question)
    with st.chat_message("assistant"):
        show_result(old_result)

if question:
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching ..."):
            result = ask(question, make_index(tuple(passages), semantic), model, web_search if use_web else None)
        show_result(result)
    chat.append((question, result))
