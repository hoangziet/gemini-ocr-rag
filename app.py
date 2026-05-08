import os 
import chromadb

import streamlit as st 
from google import genai 

from query import generate_response, get_relevant_chunks,rewrite_query_with_history
from configs import VECTOR_DB_PATH, COLLECTION_NAME

@st.cache_resource
def init_system():
    # Initialize Gemini client and ChromaDB collection
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    db = chromadb.PersistentClient(path=VECTOR_DB_PATH)
    collection = db.get_collection(name=COLLECTION_NAME)
    return client, collection


# Initialize system
client, collection = init_system()


### Streamlit UI ###
st.title("Financial RAG System")

# Sidebar 
with st.sidebar:
    st.header("About")
    st.write("Q&A system for financial documents using Gemini and ChromaDB.")
    st.success("Database Loaded!")

# Initialize chat history 
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if user_question := st.chat_input("Ask a question about your financial documents:"):
    # 1. Show user query and save to chat history
    st.chat_message("user").markdown(user_question)
    st.session_state.messages.append({"role": "user", "content": user_question})

    # 2. Show thinking 
    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant information..."):
            rewritten_question = rewrite_query_with_history(user_question, st.session_state.messages, client)
            context = get_relevant_chunks(rewritten_question, collection, client)
            answer = generate_response(rewritten_question, context, client)
        st.markdown(answer)
        
    # 3. Save assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": answer})
