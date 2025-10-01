import os, json
from typing import List, Dict
from fastapi import FastAPI
from pydantic import BaseModel
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from .roki_logic import is_in_domain, FALLBACK


INDEX_DIR = "index"
DOCS_JSON = os.path.join(INDEX_DIR, "docs.json")
FAISS_INDEX = os.path.join(INDEX_DIR, "faiss.index")
EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

app = FastAPI(title="Roki API", version="1.0")

class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    mode: str = "extractive"

class AskResponse(BaseModel):
    answer: str
    sources: List[Dict]

with open(DOCS_JSON, "r") as f:
    DOCS = json.load(f)

INDEX = faiss.read_index(FAISS_INDEX)
EMB_MODEL = SentenceTransformer(EMB_MODEL_NAME)

def retrieve(question: str, top_k: int):
    q_emb = EMB_MODEL.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)
    scores, idxs = INDEX.search(q_emb, top_k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        doc = DOCS[int(idx)]
        results.append({"score": float(score), "id": doc["id"], "content": doc["content"], "metadata": doc["metadata"]})
    return results

def compose_extractive(question: str, hits: List[Dict]) -> str:
    lines = [f"Question: {question}", "Answer:"]
    for h in hits:
        snippet = "\n".join(h["content"].split("\n")[:2])
        lines.append(f"- {snippet}")
    lines.append("Citations: " + ", ".join(f"[{h['id']}]" for h in hits))
    return "\n".join(lines)

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not is_in_domain(req.question):
        return AskResponse(answer=FALLBACK, sources=[])
    hits = retrieve(req.question, req.top_k)
    answer = compose_extractive(req.question, hits)
    sources = [{"id": h["id"], "score": h["score"], "metadata": h["metadata"]} for h in hits]
    return AskResponse(answer=answer, sources=sources)
