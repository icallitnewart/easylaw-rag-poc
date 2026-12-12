"""질문과 가까운 청크를 찾습니다.

1단계: search()        벡터 검색 (화요일 03_search.py)
2단계: hybrid_search() 벡터 + BM25 후보를 RRF로 합치기 (수요일 03_rrf.py)
       rerank()        BGE로 후보를 다시 채점 (수요일 04_rerank.py)
       category        documents.category로 검색 범위 좁히기 (수요일 06_payload, 목요일 03_search.sql)

python rag/search.py "질문"            # 벡터 검색 상위 3개
python rag/search.py --hybrid "질문"   # 혼합 검색 + 재정렬
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import embed, rerank as bge_scores  # noqa: E402
from rag.bm25 import index as bm25_index  # noqa: E402
from rag.db import connect  # noqa: E402

TOP_K = 3
POOL = 20      # 벡터·BM25에서 각각 가져올 후보 수
RRF_K = 60     # RRF 상수: 1 / (60 + 순위)
CANDIDATES = 8  # RRF 뒤 재정렬할 후보 수

COLUMNS = "c.id, d.title, d.category, c.heading, c.text, c.url"
KEYS = ("id", "title", "category", "heading", "text", "url")


def categories():
    with connect() as db:
        return [r[0] for r in db.execute("SELECT DISTINCT category FROM documents ORDER BY category")]


def search(question, k=TOP_K, *, document_id=None, category=None):
    """벡터 검색: 질문(query:)과 코사인 거리가 가까운 순."""
    vector = embed([f"query: {question}"])[0]
    with connect() as db:
        rows = db.execute(
            f"""
            SELECT {COLUMNS}, cosine_distance(c.vector, ?) AS distance
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE (? IS NULL OR c.document_id = ?) AND (? IS NULL OR d.category = ?)
            ORDER BY distance, c.id
            LIMIT ?
            """,
            (vector, document_id, document_id, category, category, k),
        ).fetchall()
    return [dict(zip(KEYS + ("distance",), row)) for row in rows]


def keyword_search(question, k=POOL, *, category=None):
    """BM25 검색: 분야 필터가 있으면 그 분야 청크 안에서만."""
    allowed = None
    if category:
        with connect() as db:
            allowed = {r[0] for r in db.execute(
                "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.category = ?",
                (category,))}
    return [{"id": i, "bm25": s} for s, i in bm25_index().top(question, k, allowed)]


def fetch(ids):
    if not ids:
        return {}
    with connect() as db:
        rows = db.execute(
            f"SELECT {COLUMNS} FROM chunks c JOIN documents d ON d.id = c.document_id "
            f"WHERE c.id IN ({','.join('?' * len(ids))})", list(ids)).fetchall()
    return {r[0]: dict(zip(KEYS, r)) for r in rows}


def hybrid_search(question, k=CANDIDATES, *, category=None, pool=POOL):
    """벡터 후보와 BM25 후보의 순위를 RRF로 합칩니다. 양쪽에 있으면 점수를 더합니다."""
    vector_hits = search(question, pool, category=category)
    keyword_hits = keyword_search(question, pool, category=category)
    merged = {}
    for rank, h in enumerate(vector_hits, start=1):
        merged[h["id"]] = {**h, "vector_rank": rank, "bm25_rank": None, "bm25": None,
                           "rrf": 1 / (RRF_K + rank)}
    rows = fetch([h["id"] for h in keyword_hits if h["id"] not in merged])
    for rank, h in enumerate(keyword_hits, start=1):
        item = merged.get(h["id"]) or {**rows[h["id"]], "vector_rank": None, "distance": None, "rrf": 0.0}
        item.update(bm25_rank=rank, bm25=h["bm25"], rrf=item["rrf"] + 1 / (RRF_K + rank))
        merged[h["id"]] = item
    ranked = sorted(merged.values(), key=lambda h: (-h["rrf"], h["id"]))[:k]
    best = vector_hits[0]["distance"] if vector_hits else None
    return ranked, best


def rerank(question, hits):
    """BGE로 (질문, 청크) 쌍을 채점해 높은 순으로 다시 정렬합니다."""
    if not hits:
        return []
    scores = bge_scores([(question, f"{h['heading']}\n{h['text']}") for h in hits])
    return sorted(({**h, "rerank": s} for h, s in zip(hits, scores)), key=lambda h: -h["rerank"])


if __name__ == "__main__":
    args = sys.argv[1:]
    hybrid = "--hybrid" in args
    question = " ".join(a for a in args if a != "--hybrid") or "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요"
    print(f"질문: {question}")
    if not hybrid:
        for rank, hit in enumerate(search(question), start=1):
            print(f"\n{rank}위 · 거리 {hit['distance']:.3f} · {hit['heading']}")
            print(hit["text"][:200].replace("\n", " ") + "…")
    else:
        candidates, best = hybrid_search(question)
        print(f"벡터 1위 거리 {best:.3f}\n\n[RRF 후보 → BGE 재정렬]")
        for n, h in enumerate(rerank(question, candidates), start=1):
            v = h["vector_rank"] or "—"
            b = h["bm25_rank"] or "—"
            print(f"  {n}. BGE {h['rerank']:6.2f} · RRF {h['rrf']:.4f} (벡터 {v} / BM25 {b}) · {h['heading'][:60]}")
