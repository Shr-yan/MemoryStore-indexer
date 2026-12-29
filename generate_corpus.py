import json
from pathlib import Path

TOPICS = [
    ("python", "NumPy vectorization", "Replace nested Python loops with vectorized NumPy ufuncs and benchmark with timeit."),
    ("backend", "FastAPI JWT middleware", "Validate bearer tokens with HTTPBearer dependencies and return 401 on invalid claims."),
    ("devops", "Docker multi-stage builds", "Compile in a slim builder stage and copy only the venv into a minimal runtime image."),
    ("ml", "Cross-validation splits", "Use StratifiedKFold for imbalanced labels to prevent data leakage during model selection."),
    ("nlp", "Chunking transcripts", "Split long transcripts with overlap so semantic embeddings preserve sentence boundaries."),
    ("agents", "Tool-calling retries", "Wrap LLM JSON calls with Pydantic validation and exponential backoff on 429 errors."),
    ("sql", "Composite B-tree indexes", "Order index columns by equality filters first, then range predicates to cut scan cost."),
    ("rag", "Hybrid BM25 + dense search", "Combine lexical keyword hits with cosine similarity and rerank the top candidates."),
    ("frontend", "Debounced search input", "Delay API search calls by 250ms and cancel stale requests with AbortController."),
    ("observability", "Structured latency logs", "Record p50/p95/p99 timings and token counts per stage to isolate cold starts."),
    ("git", "Interactive rebase cleanup", "Squash WIP commits before opening a PR so reviewers can read the diff cleanly."),
    ("security", "Secrets hygiene in CI", "Store API keys in environment variables and block commits containing token prefixes."),
    ("async", "FastAPI background tasks", "Offload non-blocking indexing jobs without stalling user-facing HTTP responses."),
    ("eval", "Hit@K and MRR checks", "Track whether expected documents appear in top-3 results across regression queries."),
    ("data", "Schema drift checks", "Validate incoming JSON payloads at ingestion boundaries before writing to disk."),
    ("caching", "Embedding memoization", "Hash normalized text to skip recomputing vectors for unchanged transcripts."),
    ("prompts", "Deterministic JSON prompts", "Use low temperature and explicit field definitions to reduce malformed outputs."),
    ("testing", "Golden fixture datasets", "Keep small reproducible transcript fixtures for fast CI smoke verification."),
    ("api", "Idempotent ingest keys", "Deduplicate records by video_id so retries never corrupt the vector index."),
    ("perf", "FP16 vs FP32 vectors", "Quantize stored embeddings to reduce memory footprint with minimal recall loss."),
    ("search", "Metadata pre-filtering", "Filter by category or creator before vector scoring to narrow candidate sets."),
    ("audio", "Whisper chunking basics", "Normalize audio loudness and split long clips before speech-to-text passes."),
    ("llm", "Context window budgeting", "Truncate noisy filler captions while preserving titles and timestamps."),
    ("deploy", "Healthcheck endpoints", "Expose lightweight /health routes for container readiness and uptime probes."),
    ("product", "Smart video collections", "Group saved clips into actionable checklists based on extracted action items."),
]

corpus = []
eval_set = []
for i, (cat, title, tip) in enumerate(TOPICS, start=1):
    vid = f"vid_{i:02d}"
    corpus.append({
        "video_id": vid,
        "title": f"{title} in 60s",
        "url": f"https://example.com/shorts/{vid}",
        "transcript": f"{tip} Practical short-form walkthrough for {cat} workflows.",
    })
    if i <= 20:
        eval_set.append({"query": f"{title.lower()} {cat}", "expected_id": vid})

Path("corpus_25.json").write_text(json.dumps(corpus, indent=2), encoding="utf-8")
Path("eval_20.json").write_text(json.dumps(eval_set, indent=2), encoding="utf-8")
print(f"Wrote {len(corpus)} transcripts and {len(eval_set)} eval queries.")