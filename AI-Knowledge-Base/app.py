"""PDF knowledge base with LangChain, ChromaDB, and grounded answers."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / ".data"
UPLOAD_DIR = DATA_DIR / "pdfs"
VECTOR_DIR = DATA_DIR / "chroma"
COLLECTION_NAME = "knowledge_base"

st.set_page_config(page_title="PaperTrail | PDF Knowledge Base", page_icon="📚", layout="wide")


def read_secret() -> str:
    """Use an environment variable or Streamlit secret; never persist the key."""
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except Exception:
        return ""


def get_vector_store(api_key: str) -> Chroma:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DIR),
    )


def index_pdfs(files: list[st.runtime.uploaded_file_manager.UploadedFile], api_key: str) -> tuple[int, int]:
    """Parse, split, embed, and save PDFs in a local Chroma collection."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    all_pages: list[Document] = []
    for uploaded in files:
        safe_name = Path(uploaded.name).name
        target = UPLOAD_DIR / safe_name
        target.write_bytes(uploaded.getvalue())
        pages = PyPDFLoader(str(target)).load()
        for page in pages:
            page.metadata["source_name"] = safe_name
            page.metadata["page_number"] = int(page.metadata.get("page", 0)) + 1
        all_pages.extend(pages)

    if not all_pages:
        raise ValueError("No readable pages found in the uploaded PDFs.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=180)
    chunks = splitter.split_documents(all_pages)
    if not chunks:
        raise ValueError("The PDFs did not contain any extractable text.")

    # Re-indexing replaces the local knowledge base with the selected PDFs.
    if VECTOR_DIR.exists():
        shutil.rmtree(VECTOR_DIR)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key),
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DIR),
    )
    st.session_state.vector_store = store
    return len(all_pages), len(chunks)


def answer_question(question: str, api_key: str, model: str, temperature: float, top_k: int) -> tuple[str, list[dict[str, object]]]:
    store: Chroma = st.session_state.vector_store
    matches = store.similarity_search(question, k=top_k)
    if not matches:
        return "I couldn't find relevant information in the indexed PDFs.", []

    source_blocks: list[str] = []
    sources: list[dict[str, object]] = []
    for number, doc in enumerate(matches, start=1):
        name = str(doc.metadata.get("source_name", Path(str(doc.metadata.get("source", "PDF"))).name))
        page = int(doc.metadata.get("page_number", int(doc.metadata.get("page", 0)) + 1))
        source_blocks.append(f"[S{number}] {name}, page {page}\n{doc.page_content}")
        sources.append({"label": f"S{number}", "name": name, "page": page, "text": doc.page_content})

    history = st.session_state.messages[-8:]
    chat_history = []
    for item in history:
        if item["role"] == "user":
            chat_history.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            chat_history.append(AIMessage(content=item["content"]))

    system_prompt = (
        "You are PaperTrail, a careful research assistant. Answer using only the supplied PDF excerpts. "
        "If the excerpts do not contain the answer, say so clearly. Cite every factual claim with the matching "
        "source labels like [S1] or [S2]. Never invent a source, page, quote, or fact. Keep the answer clear and concise."
    )
    user_prompt = (
        f"PDF excerpts:\n\n{chr(10).join(source_blocks)}\n\n"
        f"Recent conversation (for context only):\n{chat_history}\n\nQuestion: {question}"
    )
    llm = ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    return str(response.content), sources


st.title("📚 PaperTrail")
st.caption("Ask questions about your PDFs and get answers grounded in the documents, with page citations.")

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = read_secret()
    if not api_key:
        api_key = st.text_input("OpenAI API key", type="password", help="Used for embeddings and answers. It stays in this session and is never saved to disk.")
    model = st.selectbox("Answer model", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"])
    temperature = st.slider("Answer creativity", 0.0, 1.0, 0.2, 0.1)
    top_k = st.slider("Sources to retrieve", 2, 8, 5)
    st.divider()
    st.caption("PDF text is split into chunks, embedded, and stored in a local ChromaDB folder.")

    st.subheader("1 · Add documents")
    uploads = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Index selected PDFs", type="primary", disabled=not uploads or not api_key, use_container_width=True):
        try:
            with st.spinner("Reading PDFs and building the knowledge base…"):
                page_count, chunk_count = index_pdfs(uploads, api_key)
            st.session_state.messages = []
            st.success(f"Indexed {len(uploads)} PDF(s), {page_count} page(s), {chunk_count} chunks.")
        except Exception as exc:
            st.error(f"Could not index the PDFs: {exc}")

    if VECTOR_DIR.exists() and "vector_store" not in st.session_state and api_key:
        try:
            st.session_state.vector_store = get_vector_store(api_key)
        except Exception:
            pass

    if "vector_store" in st.session_state:
        st.success("Knowledge base is ready")
        if st.button("Clear knowledge base", use_container_width=True):
            st.session_state.pop("vector_store", None)
            st.session_state.messages = []
            if VECTOR_DIR.exists():
                shutil.rmtree(VECTOR_DIR)
            if UPLOAD_DIR.exists():
                shutil.rmtree(UPLOAD_DIR)
            st.rerun()

if not api_key:
    st.info("Add your OpenAI API key in the sidebar to index documents and ask questions.")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📎 Sources"):
                for source in message["sources"]:
                    st.markdown(f"**[{source['label']}] {source['name']} · page {source['page']}**")
                    st.caption(str(source["text"])[:800])

question = st.chat_input("Ask something from your indexed PDFs…", disabled="vector_store" not in st.session_state or not api_key)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your PDFs…"):
                answer, sources = answer_question(question, api_key, model, temperature, top_k)
            st.markdown(answer)
            if sources:
                with st.expander("📎 Sources"):
                    for source in sources:
                        st.markdown(f"**[{source['label']}] {source['name']} · page {source['page']}**")
                        st.caption(str(source["text"])[:800])
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as exc:
            st.error(f"The answer could not be generated: {exc}")
            st.session_state.messages.pop()

st.divider()
st.caption("Answers can be incomplete. Check the cited PDF pages before relying on important details.")
