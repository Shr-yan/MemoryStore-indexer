import json
from pipeline import search_index

EVAL_SET = [
    ("vectorize numpy loops faster", "vid_01"),
    ("jwt auth middleware fastapi", "vid_02"),
    ("smaller docker image multi stage", "vid_03"),
    # Add up to 20 queries covering your 25-50 video corpus
]


def main():
    hits = 0
    total_ms = 0.0
    for query, expected_id in EVAL_SET:
        out = search_index(query, top_k=3)
        total_ms += out["latency_ms"]
        ids = [r["video_id"] for r in out["results"]]
        hit = expected_id in ids
        hits += int(hit)
        print(f"[{'PASS' if hit else 'FAIL'}] {query} -> {ids} ({out['latency_ms']} ms)")

    n = len(EVAL_SET)
    print(json.dumps({
        "queries": n,
        "hit_at_3": round(hits / max(n, 1), 3),
        "avg_search_latency_ms": round(total_ms / max(n, 1), 2),
        "cost_usd": 0.0,
    }, indent=2))


if __name__ == "__main__":
    main()