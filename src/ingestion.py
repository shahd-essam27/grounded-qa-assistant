from src.config import (
    DOCUMENTS_DIR,
    COLLECTION_NAME
)

from src.data_loader import load_documents

from src.chunking import split_documents

from src.embeddings import (
    load_embedding_model,
    generate_embeddings
)

from src.vector_store import (
    get_collection,
    store_chunks
)


# =====================================
# 7. Run complete ingestion pipeline
# =====================================

def ingest_documents(
    directory=DOCUMENTS_DIR,
    collection_name=COLLECTION_NAME
):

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