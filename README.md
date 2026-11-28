# AI-Powered RAG PDF Chatbot

An AI-powered PDF Question Answering application built using **Retrieval-Augmented Generation (RAG)**, LangChain, FAISS, Google Gemini API, and FastAPI.

Upload your PDF documents and ask questions in natural language. The application retrieves relevant document content and generates context-aware answers using Google Gemini, along with source references.

## Features

- **PDF Upload:** Upload up to 3 PDF documents in one session.
- **Text Extraction:** Extract readable text from PDF pages using PyPDF2.
- **Text Chunking:** Split extracted text into smaller overlapping chunks.
- **Vector Embeddings:** Generate embeddings using Google's Gemini embedding model.
- **Vector Search:** Store and retrieve relevant chunks using FAISS.
- **AI-Powered Answers:** Generate contextual responses using Gemini.
- **Source References:** Display source filenames, page numbers, and relevant text snippets.
- **REST API:** FastAPI endpoints for document upload and question answering.
- **Interactive UI:** HTML-based chatbot interface served by FastAPI.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| LLM | Google Gemini API |
| Framework | LangChain |
| Embeddings | Google Gemini Embeddings |
| Vector Database | FAISS |
| PDF Processing | PyPDF2 |
| API Server | Uvicorn |

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[HTML Chat Interface]
    B --> C[FastAPI Backend]
    C --> D[PDF Upload]
    D --> E[PyPDF2 Text Extraction]
    E --> F[Text Chunking]
    F --> G[Gemini Embeddings]
    G --> H[FAISS Vector Store]
    B --> I[User Question]
    I --> C
    C --> J[Similarity Search]
    H --> J
    J --> K[Relevant Document Chunks]
    K --> L[Prompt Construction]
    L --> M[Gemini LLM]
    M --> N[Answer and Source References]
    N --> B
```

## How It Works

1. The user uploads PDF documents through the chatbot interface.
2. FastAPI receives and validates the uploaded files.
3. PyPDF2 extracts readable text from each PDF page.
4. LangChain's RecursiveCharacterTextSplitter divides the extracted text into chunks.
5. Google Gemini generates embeddings for the document chunks.
6. FAISS creates an in-memory vector index.
7. When the user asks a question, the application performs similarity search to retrieve the most relevant chunks.
8. Retrieved content is passed to Gemini with the user's question.
9. Gemini generates a context-aware answer based on the retrieved document content.
10. The application returns the answer along with source filenames, page numbers, and snippets.

## Project Structure

```text
RAG-PDF-Chatbot/
│
├── static/
│   └── index.html
│
├── app.py
├── main.py
├── rag.py
├── requirements.txt
├── README.md
└── .gitignore
```

| File | Description |
|---|---|
| `main.py` | FastAPI application and REST API endpoints |
| `rag.py` | Core RAG pipeline: extraction, chunking, embeddings, retrieval, and generation |
| `app.py` | Additional Streamlit application code |
| `static/index.html` | HTML chatbot interface |
| `requirements.txt` | Python dependencies |

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kanakkushwaha-svg/RAG-PDF-Chatbot.git
cd RAG-PDF-Chatbot
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key

# Optional model configuration
CHAT_MODEL=gemini-3.5-flash
EMBED_MODEL=models/gemini-embedding-2
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never commit your `.env` file or expose your API key publicly.

### 5. Run the application

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

Open the chatbot:

```text
http://127.0.0.1:8000
```

Explore the API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the chatbot interface |
| GET | `/health` | Checks API health and model configuration |
| POST | `/upload` | Uploads PDF files and creates a RAG session |
| POST | `/ask` | Accepts a question and returns an AI-generated answer with sources |

### Example API Workflow

**Upload PDF:**

`POST /upload`

Send one or more PDF files using multipart/form-data with the field name `files`.

**Ask a Question:**

`POST /ask`

```json
{
  "session_id": "your_session_id",
  "question": "What are the main topics covered in this document?"
}
```

## Current Limitations

- Supports text-based PDFs; scanned/image-only PDFs are not supported yet.
- Maximum 3 PDF files per upload request.
- Maximum file size is 10 MB per PDF.
- Maximum 400 chunks per session.
- FAISS indexes and session data are stored in application memory and are not persistent across server restarts.
- Gemini API usage is subject to Google's quota and rate limits.



## Future Improvements

- OCR support for scanned PDFs.
- Persistent vector database storage.
- Chat history and conversation management.
- Improved error handling and API rate-limit management.
- Cloud deployment.

