import time
import hashlib
from pathlib import Path

import streamlit as st

from src.config import (
    DATA_DIR,
    COLLECTION_NAME,
    LLM_MODEL
)

from src.ingestion import ingest_documents

from src.generation import ask_question

from src.embeddings import load_embedding_model

from src.reranking import load_reranker

from src.vector_store import get_collection


# =====================================
# 1. Page configuration
# =====================================

st.set_page_config(
    page_title="Grounded Q&A Assistant",
    page_icon="📚",
    layout="wide"
)


# =====================================
# 2. Session initialization
# =====================================

if "histories" not in st.session_state:

    st.session_state.histories = {}


# =====================================
# 3. Load reusable models
# =====================================

@st.cache_resource
def get_embedding_model():

    return load_embedding_model()


@st.cache_resource
def get_reranker_model():

    return load_reranker()


# =====================================
# 4. Save uploaded documents
# =====================================

def save_uploaded_documents(files, directory):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    for file in files:

        filename = Path(file.name).name

        destination = directory / filename

        destination.write_bytes(
            file.getbuffer()
        )


# =====================================
# 5. Display answers and sources
# =====================================

def display_answer(result):

    st.markdown(result["answer"])

    sources = result["sources"]

    if sources:

        with st.expander("Sources and evidence"):

            for source in sources:

                st.write(
                    f"[{source['citation']}] "
                    f"{source['source']} "
                    f"- Page {source['page']}"
                )

                st.text(source["text"])

                st.caption(
                    f"Similarity: "
                    f"{source['similarity']:.3f}"
                )

                if source["rerank_score"] is not None:

                    st.caption(
                        f"Rerank score: "
                        f"{source['rerank_score']:.3f}"
                    )

                st.divider()

    else:

        st.caption("No cited sources returned.")

    with st.expander("Retrieved passages"):

        for chunk in result["retrieved_chunks"]:

            st.write(
                chunk["metadata"]["source"],
                "- Page",
                chunk["metadata"]["page"]
            )

            st.text(chunk["text"])

            st.divider()

    if "duration" in result:

        st.caption(
            f"Response time: "
            f"{result['duration']:.2f} seconds"
        )


# =====================================
# 6. Sidebar
# =====================================

with st.sidebar:

    st.header("Knowledge Base")

    knowledge_base = st.text_input(
        "Knowledge base name",
        value="AI Roadmaps"
    ).strip()

    if not knowledge_base:

        st.warning("Enter a knowledge base name.")

        st.stop()

    if knowledge_base == "AI Roadmaps":

        collection_name = COLLECTION_NAME

        document_directory = DATA_DIR / "documents"

    else:

        identifier = hashlib.sha256(
            knowledge_base.encode("utf-8")
        ).hexdigest()[:24]

        collection_name = f"kb_{identifier}"

        document_directory = (
            DATA_DIR
            / "knowledge_bases"
            / collection_name
        )

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploads_{collection_name}"
    )

    if st.button(
        "Process documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Upload at least one PDF.")

        else:

            try:

                with st.spinner(
                    "Processing documents..."
                ):

                    save_uploaded_documents(
                        uploaded_files,
                        document_directory
                    )

                    total = ingest_documents(
                        directory=document_directory,
                        collection_name=collection_name
                    )

                st.success(
                    f"{total} chunks stored successfully."
                )

                st.session_state.histories[
                    collection_name
                ] = []

            except Exception as error:

                st.error(
                    f"Document processing failed: {error}"
                )

    st.divider()

    collection = get_collection(collection_name)

    chunk_count = collection.count()

    st.metric(
        "Indexed chunks",
        chunk_count
    )

    st.divider()

    st.subheader("Retrieval settings")

    use_reranking = st.checkbox(
        "Enable re-ranking",
        value=True
    )

    st.caption(f"Generation model: {LLM_MODEL}")

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):

        st.session_state.histories[
            collection_name
        ] = []


# =====================================
# 7. Main interface
# =====================================

st.title("Grounded Q&A Assistant")

st.caption(
    "Ask questions about your documents "
    "and receive answers with supporting evidence."
)

st.write(f"Active knowledge base: {knowledge_base}")


# =====================================
# 8. Conversation history
# =====================================

history = st.session_state.histories.setdefault(
    collection_name,
    []
)

for message in history:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            display_answer(message["result"])


# =====================================
# 9. Receive and process questions
# =====================================

if chunk_count == 0:

    st.info(
        "Upload and process documents "
        "before asking questions."
    )

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=(chunk_count == 0)
)

if question and question.strip():

    history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Retrieving evidence and generating answer..."
            ):

                start = time.perf_counter()

                embedding_model = get_embedding_model()

                reranker_model = (
                    get_reranker_model()
                    if use_reranking
                    else None
                )

                result = ask_question(
                    question,
                    collection_name=collection_name,
                    embedding_model=embedding_model,
                    reranker_model=reranker_model,
                    use_reranking=use_reranking
                )

                result["duration"] = (
                    time.perf_counter() - start
                )

            display_answer(result)

            history.append({
                "role": "assistant",
                "result": result
            })

        except Exception as error:

            st.error(
                f"Could not generate an answer: {error}"
            )