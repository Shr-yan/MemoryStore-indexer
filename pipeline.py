import json
import os
import time
from pathlib import Path
from typing import List

import numpy as np
from groq import Groq
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

INDEX_PATH = Path("index_store.json")
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"  # Check Groq console free-tier list if rotated

_embedder = None

import time

def call_with_retry(fn, max_retries: int = 4):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            if ("429" in msg or "rate limit" in msg) and attempt < max_retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder


class VideoExtraction(BaseModel):
    summary: str = Field(..., description="1-2 sentence concise summary")
    category: str = Field(..., description="Primary domain tag e.g. python, backend, ml, devops")
    tags: List[str] = Field(default_factory=list)
    action_items: List[str] = Field(default_factory=list)
    key_entities: List[str] = Field(default_factory=list)


def extract_metadata(client: Groq, item: dict) -> tuple[VideoExtraction, dict]:
    t0 = time.perf_counter()
    prompt = (
        "Extract structured metadata from this short-form video transcript.\n"
        f"Title: {item['title']}\n"
        f"Transcript: {item['transcript']}\n"
        "Return strict JSON matching this schema: "
        '{"summary": str, "category": str, "tags": [str], "action_items": [str], "key_entities": [str]}'
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You output only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    raw = resp.choices[0].message.content or "{}"
    parsed = VideoExtraction.model_validate_json(raw)
    parsed.tags = list(dict.fromkeys(t.strip() for t in parsed.tags if t.strip()))[:6]
    parsed.action_items = list(dict.fromkeys(a.strip() for a in parsed.action_items if a.strip()))[:5]
    parsed.key_entities = list(dict.fromkeys(e.strip() for e in parsed.key_entities if e.strip()))[:6]
    usage = resp.usage
    metrics = {
        "extract_latency_ms": round(elapsed_ms, 2),
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "actual_cost_usd": 0.0,
    }
    return parsed, metrics


def build_index(input_path: str = "sample_transcripts.json") -> dict:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")

    client = Groq(api_key=api_key)
    embedder = get_embedder()
    items = json.loads(Path(input_path).read_text(encoding="utf-8"))

    records = []
    total_extract_ms = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for item in items:
        meta, metrics = extract_metadata(client, item)
        search_text = (
            f"{item['title']} | {meta.category} | {meta.summary} | "
            f"Tags: {', '.join(meta.tags)} | Actions: {' ; '.join(meta.action_items)}"
        )
        vec = embedder.encode(search_text, normalize_embeddings=True).tolist()

        records.append({
            "video_id": item["video_id"],
            "title": item["title"],
            "url": item.get("url", ""),
            "transcript": item["transcript"],
            "metadata": meta.model_dump(),
            "embedding": vec,
            "metrics": metrics,
        })
        total_extract_ms += metrics["extract_latency_ms"]
        total_prompt_tokens += metrics["prompt_tokens"]
        total_completion_tokens += metrics["completion_tokens"]

    store = {
        "embed_model": EMBED_MODEL_NAME,
        "llm_model": LLM_MODEL,
        "count": len(records),
        "totals": {
            "extract_latency_ms": round(total_extract_ms, 2),
            "avg_extract_latency_ms": round(total_extract_ms / max(len(records), 1), 2),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "actual_cost_usd": 0.0,
        },
        "records": records,
    }
    INDEX_PATH.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return store


def search_index(query: str, top_k: int = 3, category: str | None = None) -> dict:
    t0 = time.perf_counter()
    if not INDEX_PATH.exists():
        raise FileNotFoundError("index_store.json not found. Run POST /ingest first.")

    store = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    records = store["records"]
    if category:
        records = [r for r in records if r["metadata"]["category"].lower() == category.lower()]

    if not records:
        return {"query": query, "latency_ms": 0.0, "results": []}

    embedder = get_embedder()
    q_vec = embedder.encode(query, normalize_embeddings=True)
    doc_vecs = np.array([r["embedding"] for r in records], dtype=np.float32)
    scores = doc_vecs @ q_vec

    q_terms = set(query.lower().split())
    ranked = []
    for rec, emb_score in zip(records, scores):
        text_blob = f"{rec['title']} {rec['metadata']['summary']} {' '.join(rec['metadata']['tags'])}".lower()
        lexical_hits = sum(1 for t in q_terms if t in text_blob)
        hybrid_score = 0.85 * float(emb_score) + 0.15 * min(lexical_hits / max(len(q_terms), 1), 1.0)
        ranked.append((hybrid_score, float(emb_score), rec))

    ranked.sort(key=lambda x: x[0], reverse=True)
    results = [
        {
            "video_id": rec["video_id"],
            "title": rec["title"],
            "url": rec["url"],
            "score": round(score, 4),
            "cosine_similarity": round(cos, 4),
            "metadata": rec["metadata"],
        }
        for score, cos, rec in ranked[:top_k]
    ]
    return {
        "query": query,
        "top_k": top_k,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        "cost_usd": 0.0,
        "results": results,
    }