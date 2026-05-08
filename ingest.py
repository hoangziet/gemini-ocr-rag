import os 
import chromadb 
import time
import pickle
import logging

from google import genai
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

from utils.loader import load_pdf_hybrid 
from utils.tokenizer import tokenize
from utils.processor import fixed_size_chunking
from configs import EMBEDDING_MODEL, VECTOR_DB_PATH, COLLECTION_NAME, BM25_INDEX_PATH

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


# Define a helper to retry when per-minute quota is reached.
is_retriable = lambda e: (isinstance(e, genai.errors.APIError) and e.code in {429, 503})

def embed_with_retry(client, model, contents, max_retries=6):
    for attempt in range(max_retries):
        try:
            return client.models.embed_content(model=model, contents=contents)
        except Exception as e:
            if is_retriable(e):
                wait_time = 2 ** attempt
                logging.warning(f"Quota hit (429/503). Retrying in {wait_time}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait_time)
            else:
                raise e
    raise Exception("Max retries exceeded for embedding")


def process_single_file(
    file_path,
    collection,
    client,
    user_id="admin"
):
    filename = os.path.basename(file_path)
    
    ids = []
    embeddings = []
    metadatas = []
    documents = []
    
    # Get chunks
    text = load_pdf_hybrid(file_path)
    chunks = fixed_size_chunking(text)
    
    # Batch embedding with exponential backoff retry:
    try:
        batch_size = 32
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i+batch_size]
            
            emb_response = embed_with_retry(
                client=client, 
                model=EMBEDDING_MODEL, 
                contents=batch_chunks
            )
            
            for j, embedding in enumerate(emb_response.embeddings):
                chunk_idx = i + j
                ids.append(f"{user_id}_{filename}_{chunk_idx}")
                embeddings.append(embedding.values)
                documents.append(batch_chunks[j])
                metadatas.append({
                    "source": filename,
                    "user_id": user_id,
                    "visibility": "private" # or "public"
                })
        
        # Upsert to ChromaDB
        collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )
        
        print(f"Finished processing {filename} for user {user_id}.")
    except Exception as e:
        print(f"Error processing {filename} for user {user_id}: {e}")
    

def build_and_save_bm25(
    collection
):
    logging.info("Building BM25 index from ChromaDB...")
    
    # Load all documents and metadatas from ChromaDB
    all_data = collection.get(include=["documents", "metadatas"])
    documents = all_data["documents"]
    metadatas = all_data["metadatas"]

    # Tokenize documents and prepare corpus for BM25
    tokenized_corpus = [tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "documents": documents,
            "metadatas": metadatas
        }, f)
    
    logging.info(f"BM25 index built and saved to {BM25_INDEX_PATH}.")
    
    
def process_dir(
    dir_path,
    collection,
    client,
    user_id="admin"
):
    for filename in os.listdir(dir_path):
        if filename.endswith(".pdf"):
            file_path = os.path.join(dir_path, filename)
            process_single_file(file_path, collection, client, user_id)



if __name__ == "__main__":     
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    db = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    collection = db.get_or_create_collection(name=COLLECTION_NAME)
    process_dir("./data/fpt-anual-report/", collection, client)
    build_and_save_bm25(collection)