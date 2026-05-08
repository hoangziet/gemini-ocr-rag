import os 
import chromadb 
import logging
import pickle

from google import genai 
from dotenv import load_dotenv

from utils.tokenizer import tokenize
from configs import EMBEDDING_MODEL, GENERATION_MODEL, BM25_INDEX_PATH

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def vector_search(query, collection, client, retrieve_k=20):
    logging.info(f"Embedding query: {query}")
    # Embed the query 
    emb_response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
    )    
    query_embedding = emb_response.embeddings[0].values    
    
    # Retrieve relevant chunks from ChromaDB
    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=retrieve_k,
        include=["documents", "metadatas"]
    )
    return vector_results

def bm25_search(query, retrieve_k=20):
    logging.info(f"Performing BM25 search for query: {query}")
    tokenized_query = tokenize(query)
    with open(BM25_INDEX_PATH, "rb") as f:
        bm25_data = pickle.load(f)
    
    bm25 = bm25_data["bm25"]
    documents = bm25_data["documents"]
    metadatas = bm25_data["metadatas"]
    
    bm25_scores = bm25.get_scores(tokenized_query)
    
    scored_results = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)
    scored_results = scored_results[:retrieve_k]

    return scored_results, documents, metadatas

def rrf_combine(list_vectors, list_bm25, top_k):
    # Reciprocal Rank Fusion (RRF) implementation
    rrf_scores = {}
    k = 60
    
    # Tính RRF cho danh sách Vector (Rank đếm từ 0 nên phải + 1)
    for rank, doc in enumerate(list_vectors):
        rrf_scores[doc] = rrf_scores.get(doc, 0) + 1 / (rank + 1 + k)
        
    # Tính RRF cho danh sách BM25
    for rank, doc in enumerate(list_bm25):
        rrf_scores[doc] = rrf_scores.get(doc, 0) + 1 / (rank + 1 + k)

    # Sort by RRF score (từ cao xuống thấp)
    sorted_docs = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)

    # Cắt mảng lấy đúng số lượng top_k
    return sorted_docs[:top_k]

def format_chat_history(chat_history):
    lines = []
    for msg in chat_history:
        role = msg["role"]
        content = msg["content"]
        lines.append(f"{role}: {content}")

    return "\n".join(lines)

def rewrite_query_with_history(query, chat_history, client):
    if not chat_history: return query 
    
    chat_history = format_chat_history(chat_history or [])
    
    prompt = f"""
    You rewrite follow-up questions into standalone questions for a RAG search system.

    Do not answer the question.
    Only return the rewritten standalone question.
    If the question is already standalone, return it unchanged.

    Chat history:
    {chat_history}

    Follow-up question:
    {query}

    Standalone question:
    """
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )

    return response.text.strip()


def get_relevant_chunks(
    query,
    collection,
    client,
    top_k=5
):
    retrieve_k = 20
    
    vector_results = vector_search(query, collection, client, retrieve_k)
    bm25_results, all_documents, all_metadatas = bm25_search(query, retrieve_k)

    # Lấy ra danh sách nội dung (text) của các documents
    # Vector ChromaDB trả về mảng 2 chiều nên phải có [0]
    vector_docs = vector_results['documents'][0]
    vector_metas = vector_results['metadatas'][0]
    
    bm25_docs = [all_documents[idx] for idx, score in bm25_results]

    # Dùng CHÍNH NỘI DUNG (text) làm key để match RRF giữa Vector và BM25
    combined_docs = rrf_combine(vector_docs , bm25_docs, top_k)

    # Ghép Context kèm theo Nguồn (Source Metadata)
    context = ""
    for doc in combined_docs:
        # Tìm xem đoạn doc này lấy từ file nào
        if doc in vector_docs:
            idx = vector_docs.index(doc)
            source = vector_metas[idx]['source']
        else:
            idx = all_documents.index(doc)
            source = all_metadatas[idx]['source']
            
        context += f"Source: {source}\nContent: {doc}\n\n"

    return context

def generate_response(
    query,
    context,
    client,
    chat_history=None
):
    chat_history = format_chat_history(chat_history or []) 
    
    prompt = f"""
    You are a helpful assistant for answering questions based on the provided financial document context.

    Use the document context as the primary source of truth.

    If the answer is not contained within the context, say you don't know based on the provided documents.
    Answer naturally in the same language as the user's question.

    Chat history:
    {chat_history}

    Document context:
    {context}

    Current question:
    {query}

    Answer:
    """

    # Debug, write the prompt to a file
    with open("debug_prompt.txt", "w") as f:
        f.write(prompt)

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    
    return response.text


if __name__ == "__main__":
    from configs import VECTOR_DB_PATH, COLLECTION_NAME
    
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    db = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    collection = db.get_or_create_collection(name=COLLECTION_NAME)

    query = "Which individual or entity holds the highest number of shares?"
    # query = "Cho tôi các thông tin về cổ phiếu FOX."
    context = get_relevant_chunks(query, collection, client, top_k=1)
    answer = generate_response(query, context, client)

    print(f"Question: {query}")
    print(f"Answer: {answer}")