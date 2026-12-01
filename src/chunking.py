import hashlib

from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from src.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


# =====================================
# 2. Split documents into chunks
# =====================================

def split_documents(documents: list[Document]):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):

        source = chunk.metadata["source"]

        page = chunk.metadata["page"]

        unique_text = (
            f"{source}|{page}|{index}|"
            f"{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        chunk.metadata["chunk_id"] = chunk_id

    return chunks