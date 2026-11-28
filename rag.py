"""
rag.py - the RAG "brain" of the project.

Flow:  PDF bytes -> text per page -> chunks -> embeddings -> FAISS index
       question -> similar chunks -> prompt -> Gemini -> answer + sources
"""
import io
import os
import uuid
from typing import List, Tuple

from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

# ---- Settings (change these in .env, no code edit needed) -------------------
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-2")
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 200    # shared characters between neighbouring chunks
TOP_K = 4              # how many chunks we send to Gemini
MAX_CHUNKS = 400       # safety limit so one huge PDF can't eat the API quota
MAX_SESSIONS = 50      # safety limit for memory

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant that answers questions about the user's PDF documents.
Use ONLY the context below. Give a clear, well-structured answer.
If the answer is not in the context, say: "The answer is not available in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""
)

# session_id -> {"index": FAISS, "files": [...], "chunks": int}
SESSIONS: dict = {}


class RAGError(Exception):
    """Friendly error that the API can show to the user."""


def _api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RAGError("GOOGLE_API_KEY is not set on the server.")
    return key


def _embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=_api_key())


def _llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=CHAT_MODEL, google_api_key=_api_key(), temperature=0.3)


def _as_text(content) -> str:
    """Gemini can return a plain string or a list of parts; always give back a string."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        parts.append(part if isinstance(part, str) else part.get("text", ""))
    return "".join(parts)


def read_pdf_pages(filename: str, data: bytes) -> List[Tuple[str, int, str]]:
    """Return [(filename, page_number, text), ...] for every page that has text."""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()   # None on scanned pages
            if text:
                pages.append((filename, number, text))
        return pages
    except Exception:
        raise RAGError(f"Could not read '{filename}'. Is it a valid PDF?")


def create_session(files: List[Tuple[str, bytes]]) -> dict:
    """Read PDFs, chunk them, embed them ONCE and store the index in memory."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs: List[Document] = []
    for filename, data in files:
        for _, page_no, text in read_pdf_pages(filename, data):
            docs.extend(
                splitter.create_documents([text], metadatas=[{"source": filename, "page": page_no}])
            )

    if not docs:
        raise RAGError("No readable text found. Scanned/image-only PDFs are not supported yet.")
    if len(docs) > MAX_CHUNKS:
        raise RAGError(f"PDF is too large for this demo ({len(docs)} chunks, limit {MAX_CHUNKS}).")

    try:
        index = FAISS.from_documents(docs, _embeddings())
    except RAGError:
        raise
    except Exception as e:
        raise RAGError(f"Embedding failed: {str(e)[:200]}")

    if len(SESSIONS) >= MAX_SESSIONS:                 # drop the oldest session
        SESSIONS.pop(next(iter(SESSIONS)))

    session_id = uuid.uuid4().hex
    SESSIONS[session_id] = {"index": index, "files": [f for f, _ in files], "chunks": len(docs)}
    return {"session_id": session_id, "files": SESSIONS[session_id]["files"], "chunks": len(docs)}


def ask(session_id: str, question: str) -> dict:
    """Find the most relevant chunks and let Gemini answer from them."""
    session = SESSIONS.get(session_id)
    if not session:
        raise RAGError("Session not found. Please upload your PDF again.")

    try:
        matches = session["index"].similarity_search(question, k=TOP_K)
        context = "\n\n".join(
            f"[{d.metadata['source']} - page {d.metadata['page']}]\n{d.page_content}" for d in matches
        )
        reply = (PROMPT | _llm()).invoke({"context": context, "question": question})
    except RAGError:
        raise
    except Exception as e:
        raise RAGError(f"Gemini request failed: {str(e)[:200]}")

    sources = [
        {"file": d.metadata["source"], "page": d.metadata["page"], "snippet": d.page_content[:220]}
        for d in matches
    ]
    return {"answer": _as_text(reply.content), "sources": sources}
