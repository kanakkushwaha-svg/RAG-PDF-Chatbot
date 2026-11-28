"""
main.py - the FastAPI web server.

Endpoints:
  GET  /         -> the chat page (static/index.html)
  GET  /health   -> is the server alive?
  POST /upload   -> send PDF file(s), get back a session_id
  POST /ask      -> send session_id + question, get back answer + sources
Run:  uvicorn main:app --reload      then open  http://127.0.0.1:8000/docs
"""
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import rag

BASE_DIR = Path(__file__).resolve().parent
MAX_FILES = 3
MAX_FILE_MB = 10

app = FastAPI(title="AI PDF Chatbot (RAG)", version="1.0.0")

# CORS lets a browser frontend on another address talk to this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=1000)


@app.get("/", include_in_schema=False)
def home():
    """Serve the chat page."""
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chat_model": rag.CHAT_MODEL, "embed_model": rag.EMBED_MODEL}


@app.post("/upload")
def upload(files: List[UploadFile] = File(...)):
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Please upload at most {MAX_FILES} PDFs.")

    payload = []
    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            raise HTTPException(400, f"'{f.filename}' is not a PDF.")
        data = f.file.read()
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            raise HTTPException(400, f"'{f.filename}' is larger than {MAX_FILE_MB} MB.")
        payload.append((f.filename, data))

    try:
        return rag.create_session(payload)
    except rag.RAGError as e:
        raise HTTPException(400, str(e))


@app.post("/ask")
def ask(body: AskRequest):
    try:
        return rag.ask(body.session_id, body.question)
    except rag.RAGError as e:
        raise HTTPException(400, str(e))
