# Configurations for the RAG system
CHUNK_SIZE=1000
CHUNK_OVERLAP=0.
EMBEDDING_MODEL="models/gemini-embedding-2"

# Vector DB config
BM25_INDEX_PATH="./db/bm25_index.pkl"
VECTOR_DB_PATH="./db/chroma_db"
COLLECTION_NAME="finance_docs"

# Generation model config
GENERATION_MODEL="models/gemini-3.1-flash-lite"
