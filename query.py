from json import load
import os 
import chromadb 
import logging

from google import genai 
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def get_relevant_chunks(
    query,
    collection,
    client,
    top_k=5
):
    logging.info(f"Embedding query: {query}")
    # Embed the query 
    emb_response = client.models.embed_content(
        model="models/gemini-embedding-2",
        contents=query,
    )
    
    query_embedding = emb_response.embeddings[0].values
    
    # Retrieve relevant chunks from ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas"]
    )

    # Get the context from the results
    context = ""
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context += f"Source: {meta['source']}\nContent: {doc}\n\n"
    return context


def ask_gemini(
    query,
    context,
    client
):
    prompt = f"""
    You are a helpful assistant for answering questions based on the provided context. Use the following context to answer the question. If the answer is not contained within the context, say you don't know. Always use all available information from the context to provide a comprehensive answer.
    
    Context:
    {context}
    
    Question: {query}

    Answer:
    """

    # Debug, write the prompt to a file
    with open("debug_prompt.txt", "w") as f:
        f.write(prompt)

    response = client.models.generate_content(
        model="models/gemma-3-12b-it",
        contents=prompt,
    )
    
    return response.text


if __name__ == "__main__":
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_or_create_collection(name="finance_docs")

    query = "Which individual or entity holds the highest number of shares?"
    query = "Cho tôi các thông tin về cổ phiếu FOX."
    context = get_relevant_chunks(query, collection, client)
    answer = ask_gemini(query, context, client)

    print(f"Question: {query}")
    print(f"Answer: {answer}")