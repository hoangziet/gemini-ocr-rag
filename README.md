# Financial RAG System

A Retrieval-Augmented Generation (RAG) system built to process and query financial documents. This project leverages the **Google Gemini API** for generating embeddings and answers, **ChromaDB** for vector storage, and **Google Cloud Vision API** for OCR (Optical Character Recognition) on scanned PDF pages.

## Features
- **Hybrid PDF Processing:** Automatically detects scanned pages vs. digital text pages. Runs OCR only on scanned pages/images to save API calls and processing time.
- **Robust Ingestion:** Built-in exponential backoff retry mechanism to safely handle Gemini API rate limits (e.g., 429 errors).
- **Semantic Search:** Uses Gemini Embeddings and ChromaDB to fetch the most relevant context for your queries.
- **Contextual Q&A:** Uses Gemini's generative capabilities to answer specific questions based on the ingested financial reports.

## Prerequisites
- Python 3.10+
- `uv` package manager (recommended)
- A Google Gemini API Key
- Google Cloud Service Account (for Vision API OCR)

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/financial-rag-system.git
   cd financial-rag-system
   ```

2. **Set up the virtual environment & install dependencies:**
   ```bash
   uv venv
   source .venv/bin/activate
   uv pip install -r requirements.txt # (Or however you manage dependencies, e.g., uv sync)
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the root directory and add your Gemini API Key:
   ```env
   GEMINI_API_KEY="your_api_key_here"
   ```

## Usage

### 1. Data Ingestion
Place your PDF files in the `./data/fpt-anual-report/` directory (or update the path in `ingest.py`). Then run:
```bash
uv run ingest.py
```
This script will parse the PDFs, run OCR if necessary, chunk the text, generate embeddings, and store them in the local `chroma_db`.

### 2. Querying
To ask questions based on your ingested documents, run:
```bash
uv run query.py
```
You can edit the `query` variable inside `query.py` to ask different questions.

## Project Structure
- `ingest.py`: Script to process and embed PDF documents.
- `query.py`: Script to query the vector database and generate answers.
- `utils/loader.py`: Contains the logic for Hybrid PDF extraction (Fitz + Vision OCR).
- `utils/processor.py`: Contains the logic for chunking the text.
- `configs.py`: Configuration file for paths and models.
