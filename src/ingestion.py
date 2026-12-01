import hashlib
from pathlib import Path

import chromadb

from langchain_core.documents import Document

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from sentence_transformers import SentenceTransformer

from src.config import (
    DOCUMENTS_DIR,
    VECTOR_STORE_DIR,
    EMBEDDING_MODEL,
    DEVICE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    COLLECTION_NAME,
    DISTANCE_METRIC
)


# =====================================
# 1. Load PDF documents
# =====================================

def load_documents(directory=DOCUMENTS_DIR):

    directory = Path(directory)

    documents = []

    pdf_files = sorted(directory.glob("*.pdf"))

    for pdf_file in pdf_files:

        print(f"Loading: {pdf_file.name}")

        loader = PyPDFLoader(
            str(pdf_file),
            mode="page"
        )

        pages = loader.load()

        for page in pages:

            if not page.page_content.strip():
                continue

            page.metadata = {
                "source": pdf_file.name,
                "page": page.metadata["page"] + 1
            }

            documents.append(page)

    return documents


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


# =====================================
# 3. Load embedding model
# =====================================

def load_embedding_model():

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=DEVICE,
        local_files_only=True
    )

    return model


# =====================================
# 4. Generate embeddings
# =====================================

def generate_embeddings(chunks, model):

    texts = []

    for chunk in chunks:
     texts.append(chunk.page_content)

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings.tolist()


# =====================================
# 5. Connect to ChromaDB
# =====================================

def get_collection( collection_name=COLLECTION_NAME):

    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": DISTANCE_METRIC
            }
        }
    )

    return collection


# =====================================
# 6. Store chunks in ChromaDB
# =====================================

def store_chunks(chunks, embeddings, collection):

    ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    metadata = [
        chunk.metadata
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadata
    )

    return collection.count()


# =====================================
# 7. Run complete ingestion pipeline
# =====================================

def ingest_documents(directory=DOCUMENTS_DIR,collection_name=COLLECTION_NAME):

    print("\nStarting ingestion pipeline...\n")

    documents = load_documents(directory)

    if not documents:

        print("No readable PDF documents found.")

        return 0

    print(f"Readable pages: {len(documents)}")

    chunks = split_documents(documents)

    if not chunks:

        print("No text chunks were generated.")

        return 0

    print(f"Generated chunks: {len(chunks)}")

    model = load_embedding_model()

    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(
        chunks,
        model
    )

    print(f"Embedding dimensions: {len(embeddings[0])}")

    collection = get_collection(collection_name)

    total = store_chunks(
        chunks,
        embeddings,
        collection
    )

    print("\nIngestion completed successfully!")

    print(f"Collection: {collection_name}")

    print(f"Total stored chunks: {total}")

    return total


# =====================================
# Entry point
# =====================================

if __name__ == "__main__":

    ingest_documents()