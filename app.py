from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from pipeline import build_index, search_index

app = FastAPI(title="MemoryStore Search API Prototype", version="0.1.0")


class IngestRequest(BaseModel):
    input_path: str = "sample_transcripts.json"


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3
    category: str | None = None


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MemoryStore Indexer Demo</title>
  <style>
    body { margin:0; font-family: system-ui, sans-serif; background:#070d19; color:#e6eefc; padding:24px; }
    .wrap { max-width:860px; margin:0 auto; }
    .card { background:#0e192e; border:1px solid #1e335c; border-radius:12px; padding:18px; margin-bottom:16px; }
    input, button { padding:10px 12px; border-radius:8px; border:1px solid #2b477a; font-size:14px; }
    input { width:68%; background:#070d19; color:#fff; }
    button { background:#2563eb; color:#fff; cursor:pointer; font-weight:600; }
    button.sec { background:#162847; }
    pre { background:#050912; padding:12px; border-radius:8px; overflow:auto; font-size:12.5px; color:#93c5fd; }
    .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>MemoryStore — Video Indexing & Semantic Search</h1>
    <div class="card row">
      <button class="sec" onclick="ingest()">1. Ingest sample_transcripts.json</button>
      <span id="ingestStatus">Idle</span>
    </div>
    <div class="card">
      <div class="row">
        <input id="q" placeholder="Try: vectorize numpy loops faster" value="vectorize numpy loops faster" />
        <button onclick="search()">Search Top-3</button>
      </div>
      <pre id="out">Results will appear here...</pre>
    </div>
     <p style="position: fixed;  left: 50%; transform: translate(-50%, -50%); margin: 0;">Made by <b>Shreyansh</b></p>
         
  </div>
  <script>
    async function ingest() {
      document.getElementById('ingestStatus').textContent = 'Indexing...';
      const r = await fetch('/ingest', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({input_path: 'sample_transcripts.json'})
      });
      const data = await r.json();
      document.getElementById('ingestStatus').textContent = r.ok ? `Indexed ${data.indexed} videos` : (data.detail || 'Error');
    }
    async function search() {
      const q = document.getElementById('q').value;
      const r = await fetch('/search', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({query: q, top_k: 3})
      });
      const data = await r.json();
      document.getElementById('out').textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>
"""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        store = build_index(req.input_path)
        return {"indexed": store["count"], "totals": store["totals"]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/search")
def search(req: SearchRequest):
    try:
        return search_index(req.query, top_k=req.top_k, category=req.category)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))