import chromadb

from src.config import (
    VECTOR_STORE_DIR,
    COLLECTION_NAME,
    DISTANCE_METRIC
)


# =====================================
# 5. Connect to ChromaDB
# =====================================

def get_collection(
    collection_name=COLLECTION_NAME
):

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
# Search stored document chunks
# =====================================

def search_chunks(collection, query_embedding, top_k):

    total = collection.count()

    if total == 0:
        return []

    if top_k <= 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    for index in range(len(results["ids"][0])):

        chunk = {
            "id": results["ids"][0][index],

            "text": results["documents"][0][index],

            "metadata": results["metadatas"][0][index],

            "distance": float(
                results["distances"][0][index]
            ),

            "similarity": 1 - float(
                results["distances"][0][index]
            )
        }

        retrieved_chunks.append(chunk)

    return retrieved_chunks