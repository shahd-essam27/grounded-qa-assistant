from src.config import (
    COLLECTION_NAME,
    TOP_K,
    RERANK_TOP_K
)

from src.embeddings import (
    load_embedding_model,
    embed_query
)

from src.vector_store import (
    get_collection,
    search_chunks
)

from src.reranking import (
    load_reranker,
    rerank_chunks
)


# =====================================
# Retrieve relevant document chunks
# =====================================

def retrieve_documents(question,collection_name=COLLECTION_NAME,top_k=TOP_K,rerank_top_k=RERANK_TOP_K,use_reranking=True,embedding_model=None,reranker_model=None):

    if not question.strip():
        return []

    collection = get_collection(collection_name)

    if collection.count() == 0:
        return []

    if embedding_model is None:

        embedding_model = load_embedding_model()

    query_embedding = embed_query(
        question,
        embedding_model
    )

    chunks = search_chunks(
        collection,
        query_embedding,
        top_k
    )

    if not chunks:
        return []

    if use_reranking:

        if reranker_model is None:

            reranker_model = load_reranker()

        chunks = rerank_chunks(
            question,
            chunks,
            reranker_model,
            rerank_top_k
        )

    else:

        chunks = chunks[:rerank_top_k]

    return chunks


# =====================================
# Independent test
# =====================================

if __name__ == "__main__":

    question = input("Enter your question: ")

    results = retrieve_documents(question)

    for index, chunk in enumerate(results, start=1):

        print(f"\nResult {index}")

        print("Source:", chunk["metadata"]["source"])

        print("Page:", chunk["metadata"]["page"])

        print("Similarity:", chunk["similarity"])

        print("Rerank score:", chunk.get("rerank_score"))

        print("Text:", chunk["text"])

        print("-" * 50)