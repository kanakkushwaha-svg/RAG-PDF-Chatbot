# RAG PDF Chatbot – Technical Workflow

## 1. Document Upload

The user uploads PDF documents through the HTML chatbot interface.

- The frontend sends files to the FastAPI `/upload` endpoint.
- FastAPI validates file extensions, file count, and file size.
- PDF content is passed to the RAG pipeline.

## 2. Text Extraction

- PyPDF2 reads the uploaded PDF.
- Text is extracted page by page.
- Filename and page number are retained as metadata.
- PDFs without readable text are rejected.

## 3. Text Chunking

LangChain's `RecursiveCharacterTextSplitter` divides extracted text into smaller chunks.

Current configuration:
- Chunk size: 1000 characters
- Chunk overlap: 200 characters

Overlapping chunks help preserve context between neighbouring sections.

## 4. Embedding Generation

Google Gemini Embeddings convert document chunks into numerical vector representations.

These embeddings capture semantic information and support similarity-based retrieval.

## 5. Vector Storage

FAISS builds an in-memory vector index from the generated embeddings.

Each uploaded document session receives a unique session ID.

## 6. Question Processing

When the user asks a question:

1. The frontend sends the session ID and question to `/ask`.
2. FastAPI passes the request to the RAG pipeline.
3. FAISS performs similarity search.
4. The top 4 relevant document chunks are retrieved.

## 7. Contextual Answer Generation

- Retrieved chunks are combined into a context.
- The context and question are inserted into a prompt.
- Google Gemini generates the answer.
- The prompt instructs the model to answer using the supplied document context.

## 8. Response and Source Attribution

The backend returns:
- Generated answer
- Source filename
- Source page number
- Relevant text snippet

The frontend displays the response to the user.

## 9. Session Management

- FAISS indexes are maintained in application memory.
- Session IDs identify uploaded document collections.
- A maximum of 50 sessions is maintained.
- The oldest session is removed when the session limit is reached.
- Sessions are not persistent across server restarts.

## End-to-End Flow

PDF Upload → Text Extraction → Chunking → Embeddings → FAISS Index → User Query → Similarity Search → Context Retrieval → Gemini Response → Source References