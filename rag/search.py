"""질문과 가까운 청크를 SQLite에서 찾습니다 (화요일 03_search.py와 같은 흐름).

python rag/search.py "질문"  # 상위 TOP_K개 청크와 코사인 거리 출력
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import embed  # noqa: E402
from rag.db import connect  # noqa: E402

TOP_K = 3


def search(question, k=TOP_K, *, document_id=None):
    # 문서와 같은 E5를 쓰되 질문에는 query:를 붙입니다.
    vector = embed([f"query: {question}"])[0]
    with connect() as db:
        rows = db.execute(
            """
            SELECT c.id, d.title, c.heading, c.text, c.url,
                   cosine_distance(c.vector, ?) AS distance
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE (? IS NULL OR c.document_id = ?)
            ORDER BY distance, c.id
            LIMIT ?
            """,
            (vector, document_id, document_id, k),
        ).fetchall()
    keys = ("id", "title", "heading", "text", "url", "distance")
    return [dict(zip(keys, row)) for row in rows]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요"
    print(f"질문: {question}")
    for rank, hit in enumerate(search(question), start=1):
        print(f"\n{rank}위 · 거리 {hit['distance']:.3f} · {hit['heading']}")
        print(hit["text"][:200].replace("\n", " ") + "…")
