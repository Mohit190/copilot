from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from pypdf import PdfReader
from dotenv import load_dotenv
from typing import List
import os, uuid, shutil, re

load_dotenv()
app = FastAPI(title="AI Knowledge Copilot API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
documents = {}

class ChatRequest(BaseModel):
    question: str
    document_ids: List[str] = []

def extract_text(path: Path, suffix: str) -> str:
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")

def chunks(text: str, size: int = 900):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)] or []

def score_chunk(question: str, chunk: str) -> int:
    terms = set(re.findall(r"[a-zA-Z0-9]{3,}", question.lower()))
    body = chunk.lower()
    return sum(1 for term in terms if term in body)

@app.get("/")
def root():
    return {"name": "AI Knowledge Copilot API", "status": "online", "docs": "/docs"}

@app.get("/api/health")
def health():
    return {"status": "healthy", "documents": len(documents)}

@app.get("/api/documents")
def list_documents():
    return sorted(
        [{"id": d["id"], "name": d["name"], "size": d["size"], "pages": d["pages"]}
         for d in documents.values()],
        key=lambda x: x["name"].lower()
    )

@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(400, "Only PDF and TXT files are supported.")
    doc_id = str(uuid.uuid4())
    safe_name = Path(file.filename or "document").name
    dest = UPLOAD_DIR / f"{doc_id}{suffix}"
    with dest.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    try:
        text = extract_text(dest, suffix)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not read file: {exc}")
    if not text.strip():
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "No readable text found in this file.")
    docs_chunks = chunks(text)
    documents[doc_id] = {
        "id": doc_id, "name": safe_name, "size": dest.stat().st_size,
        "pages": len(PdfReader(str(dest)).pages) if suffix == ".pdf" else 1,
        "chunks": docs_chunks, "path": str(dest)
    }
    return {"id": doc_id, "name": safe_name, "size": dest.stat().st_size,
            "pages": documents[doc_id]["pages"], "chunks": len(docs_chunks)}

@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    doc = documents.pop(doc_id, None)
    if not doc:
        raise HTTPException(404, "Document not found.")
    Path(doc["path"]).unlink(missing_ok=True)
    return {"deleted": True}

@app.post("/api/chat")
async def chat(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(400, "Please enter a question.")
    selected = [d for d in documents.values()
                if not payload.document_ids or d["id"] in payload.document_ids]
    ranked = []
    for doc in selected:
        for i, chunk in enumerate(doc["chunks"]):
            score = score_chunk(question, chunk)
            if score:
                ranked.append((score, doc, i, chunk))
    ranked.sort(key=lambda x: x[0], reverse=True)
    top = ranked[:4]
    if not top:
        return {"answer": "I couldn't find a relevant passage in the selected documents. Try uploading a document or asking with more specific keywords.",
                "sources": [], "mode": "retrieval"}
    context = "\n\n".join(f"[Source: {d['name']} | section {i+1}]\n{c}" for _, d, i, c in top)
    api_key = os.getenv("OPENAI_API_KEY")
    answer = None
    mode = "demo"
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": "Answer only from the supplied document context. If the answer is absent, say so. Be concise and cite source document names."},
                    {"role": "user", "content": f"Question: {question}\n\nDocument context:\n{context}"}
                ],
                temperature=0.2
            )
            answer = response.choices[0].message.content
            mode = "openai"
        except Exception:
            answer = None
    if not answer:
        excerpts = "\n\n".join(f"**{d['name']}** — {c[:420]}{'…' if len(c)>420 else ''}" for _, d, i, c in top[:2])
        answer = ("I found these relevant passages in your knowledge base. "
                  "This is demo retrieval mode; add an OpenAI API key for generated answers.\n\n" + excerpts)
    sources = [{"document": d["name"], "section": i+1, "preview": c[:240]} for _, d, i, c in top]
    return {"answer": answer, "sources": sources, "mode": mode}
