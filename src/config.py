from pathlib import Path

# =============================
# Project paths
# =============================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"

DOCUMENTS_DIR = DATA_DIR / "documents"

VECTOR_STORE_DIR = ROOT_DIR / "vector_store"


# =============================
# AI models
# =============================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

RERANKER_CACHE_DIR = Path("E:/AI-cache/models")

LLM_MODEL = "qwen2.5:3b"

DEVICE = "cpu"


# =============================
# Chunking configuration
# =============================

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100


# =============================
# Vector database
# =============================

COLLECTION_NAME = "roadmap_documents"

DISTANCE_METRIC = "cosine"


# =============================
# Retrieval configuration
# =============================

TOP_K = 10

RERANK_TOP_K = 3


# =============================
# Generation configuration
# =============================

TEMPERATURE = 0.1

OLLAMA_BASE_URL = "http://localhost:11434"