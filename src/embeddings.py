from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL,
    DEVICE
)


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

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings.tolist()
# =====================================
# Generate question embedding
# =====================================

def embed_query(question, model):

    embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    return embedding.tolist()