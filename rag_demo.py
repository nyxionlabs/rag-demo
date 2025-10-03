# --- quiet TensorFlow / tf-keras noise (must be first lines in the file) -----
import os, warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"^(tensorflow|tf_keras)\b")
warnings.filterwarnings("ignore", category=UserWarning, module=r"^(tensorflow|tf_keras)\b")
# -----------------------------------------------------------------------------

from contextlib import asynccontextmanager
import argparse
import sys
import json
from typing import List, Dict, Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
 # AIzaSyD17tAA1QiJlGrzQXgjKc4OShU_sF2_UAI'
# --- DEV-ONLY TOKENS --------------------------------
GOOGLE_API_KEY = 'AIzaSyD17tAA1QiJlGrzQXgjKc4OShU_sF2_UAI'  # <<< put your dev key here
GEMINI_MODEL = "gemini-1.5-flash"  # or "gemini-1.5-pro" for better quality

# --- Heavy deps ----------------------------------------------------------------
try:
    from datasets import load_dataset  # type: ignore
except Exception:
    print("HuggingFace datasets is required. pip install datasets", file=sys.stderr)
    raise

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:
    print("sentence-transformers is required. pip install sentence-transformers", file=sys.stderr)
    raise

try:
    import google.generativeai as genai  # type: ignore
except Exception:
    print("google-generativeai is required. pip install google-generativeai", file=sys.stderr)
    raise

# Configure Gemini
genai.configure(api_key=GOOGLE_API_KEY)

# --- Optional API mode ---------------------------------------------------------
try:
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    FASTAPI_AVAILABLE = True
except Exception:
    FASTAPI_AVAILABLE = False

# --- Chunking params -----------------------------------------------------------
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
SQUAD_LIMIT = 2000  # Limit number of examples to load


# --- Minimal logging -----------------------------------------------------------
def log(msg: str):
    print(f"[RAG] {msg}", flush=True)


# --- Data prep ----------------------------------------------------------------
def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def load_and_prepare_squad(limit: int = SQUAD_LIMIT) -> List[Dict[str, Any]]:
    log(f"Downloading SQuAD v2 (limited to {limit} examples) ...")
    ds = load_dataset("rajpurkar/squad_v2", split=f"train[:{limit}]")

    prepared: List[Dict[str, Any]] = []
    log(f"Processing {len(ds)} examples...")

    for i, ex in enumerate(ds):
        title = ex.get("title") or ""
        context = ex.get("context") or ""
        ex_id = ex.get("id") or f"train-{i}"
        chunks = chunk_text(context, CHUNK_SIZE, CHUNK_OVERLAP)
        for j, chunk in enumerate(chunks):
            prepared.append({
                "id": f"{ex_id}::chunk{j}",
                "title": title,
                "context": chunk.strip(),
                "source_meta": {"orig_example_id": ex_id, "title": title},
            })

    log(f"Prepared {len(prepared)} chunks total.")
    return prepared


# --- RAG core -----------------------------------------------------------------
class GroundedQA:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        log(f"Initializing with embedding model: {model_name}")
        self.embed_model = SentenceTransformer(model_name)
        self.gemini_model = genai.GenerativeModel(GEMINI_MODEL)

        # Load and encode data
        self.records = load_and_prepare_squad()
        texts = [r["context"] for r in self.records]

        log(f"Encoding {len(texts)} chunks...")
        self.embeddings = self.embed_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            batch_size=256
        )
        log("Ready!")

    def retrieve(self, question: str, k: int = 5) -> List[Dict[str, Any]]:
        # Encode query
        q_emb = self.embed_model.encode([question], convert_to_numpy=True)

        # Compute cosine similarities
        similarities = cosine_similarity(q_emb, self.embeddings)[0]

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            rec = self.records[idx]
            sim = float(similarities[idx])
            results.append({
                "rank": rank,
                "similarity": sim,
                "id": rec["id"],
                "title": rec.get("title"),
                "context": rec["context"],
                "excerpt": rec["context"][:240] + ("..." if len(rec["context"]) > 240 else "")
            })

        return results

    def _build_prompt(self, question: str, retrieved: List[Dict[str, Any]]) -> str:
        context_blocks = []
        for i, rec in enumerate(retrieved, start=1):
            title = rec.get("title") or "Untitled"
            ctx = rec["context"]
            context_blocks.append(f"[Source {i} | {title}] {ctx}")
        context_text = "\n\n".join(context_blocks)

        prompt = (
            "You are a precise, grounded Q&A assistant. "
            "Answer ONLY using the provided context. If the answer is not in the context, say you don't know.\n"
            "Add citations like [Source X] inline where relevant.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer (with citations):"
        )
        return prompt

    def answer_with_citations(self, question: str, k: int = 5) -> Dict[str, Any]:
        retrieved = self.retrieve(question, k=k)
        prompt = self._build_prompt(question, retrieved)

        try:
            response = self.gemini_model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.2,
                    max_output_tokens=500,
                )
            )
            answer = response.text.strip()
        except Exception as e:
            log(f"Gemini call failed: {e}")
            answer = f"Error calling Gemini: {e}"

        return {
            "answer": answer,
            "sources": [
                {
                    "rank": r["rank"],
                    "similarity": round(r["similarity"], 4),
                    "id": r["id"],
                    "title": r.get("title"),
                    "excerpt": r["excerpt"]
                }
                for r in retrieved
            ],
        }


# --- CLI ----------------------------------------------------------------------
def cli_query(question: str, k: int = 5):
    qa = GroundedQA()
    result = qa.answer_with_citations(question, k=k)

    print("\n=== Answer ===")
    print(result["answer"])
    print("\n=== Sources ===")
    for s in result["sources"]:
        print(f"[{s['rank']}] ({s['similarity']:.4f}) {s['title']} :: {s['id']}")
        print(f"    {s['excerpt']}")


# --- API (optional) -----------------------------------------------------------
if FASTAPI_AVAILABLE:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup: warm the RAG pipeline once
        app.state.qa = GroundedQA()
        yield
        # Teardown: nothing to clean up


    app = FastAPI(title="Nyxion Labs RAG – SQuAD v2", lifespan=lifespan)


    class AskBody(BaseModel):
        question: str
        k: int = 5


    @app.post("/api/v1/assistant/query")
    def query_api(body: AskBody):
        qa: GroundedQA = app.state.qa
        res = qa.answer_with_citations(body.question, k=body.k)
        return res


# --- main ---------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Nyxion Labs – RAG on SQuAD v2 with Gemini")
    p.add_argument("--q", "--question", dest="question", type=str, help="Ask a question")
    p.add_argument("-k", type=int, default=5, help="Top-k contexts to retrieve")
    p.add_argument("--serve", action="store_true", help="Run FastAPI server on :8000")
    return p.parse_args()


def main():
    args = parse_args()

    if args.serve:
        if not FASTAPI_AVAILABLE:
            print("FastAPI not installed. pip install fastapi uvicorn pydantic", file=sys.stderr)
            sys.exit(1)
        uvicorn.run("rag_demo:app", host="0.0.0.0", port=8000, reload=False)
        return

    if args.question:
        if GOOGLE_API_KEY == 'YOUR_GOOGLE_API_KEY_HERE':
            log("WARNING: Set your GOOGLE_API_KEY at top of file.")
        cli_query(args.question, k=args.k)
        return

    print("Usage: python rag_demo.py --q 'Your question here' [-k 5]")
    print("   or: python rag_demo.py --serve")


if __name__ == "__main__":
    main()