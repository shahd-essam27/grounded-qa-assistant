from sentence_transformers import CrossEncoder

from src.config import (
    RERANKER_MODEL,
    RERANKER_CACHE_DIR,
    RERANK_TOP_K,
    DEVICE
)


# =====================================
# 1. Load re-ranking model
# =====================================

def load_reranker():

    model = CrossEncoder(
        RERANKER_MODEL,
        device=DEVICE,
        cache_folder=str(RERANKER_CACHE_DIR),
        local_files_only=True
    )

    return model


# =====================================
# 2. Re-rank retrieved chunks
# =====================================

def rerank_chunks(
    question,
    chunks,
    model,
    top_k=RERANK_TOP_K
):

    if not chunks or top_k <= 0:
        return []

    pairs = [
        (question, chunk["text"])
        for chunk in chunks
    ]

    scores = model.predict(pairs)

    ranked_chunks = []

    for chunk, score in zip(chunks, scores):

        result = chunk.copy()

        result["rerank_score"] = float(score)

        ranked_chunks.append(result)

    ranked_chunks.sort(
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )

    return ranked_chunks[:top_k]


# =====================================
# Independent test
# =====================================

if __name__ == "__main__":

    question = "What does RAG stand for?"

    chunks = [
        {"text": "Python is a programming language."},
        {"text": "RAG stands for Retrieval-Augmented Generation."},
        {"text": "Vector databases store embeddings."}
    ]

    model = load_reranker()

    results = rerank_chunks(
        question,
        chunks,
        model
    )

    for result in results:

        print(result)