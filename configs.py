# Configurations for the RAG system
CHUNK_SIZE=1000
CHUNK_OVERLAP=0.
EMBEDDING_MODEL="models/gemini-embedding-2"

# Vector DB config
VECTOR_DB_PATH="./chroma_db"
COLLECTION_NAME="finance_docs"

# Generation model config
GENERATION_MODEL="models/gemma-3-12b-it"
