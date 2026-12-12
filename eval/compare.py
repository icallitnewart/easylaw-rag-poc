"""1단계(벡터만)와 2단계(벡터+BM25 → RRF → BGE 재정렬)의 검색 결과를 비교합니다. Claude는 호출하지 않습니다.

- 자료 있는 질문: 기대 문서가 1위 / 상위 3위 안에 드는지
- 모든 질문: 벡터 1위 거리와 BGE 1위 점수 → 2단계 보류 기준(재정렬 점수) 후보 확인
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.search import hybrid_search, rerank, search  # noqa: E402

doc_of = lambda h: int(h["id"].split(":")[0])  # noqa: E731
questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
rows = []
for item in questions:
    vec = search(item["q"], 3)
    candidates, best = hybrid_search(item["q"])
    rr = rerank(item["q"], candidates)
    rows.append({**item, "vec": [doc_of(h) for h in vec], "rr": [doc_of(h) for h in rr[:3]],
                 "dist": best, "score": rr[0]["rerank"], "head": rr[0]["heading"]})
    mark = lambda docs: "—" if item["doc"] is None else ("1위" if docs[0] == item["doc"] else "3위내" if item["doc"] in docs else "실패")  # noqa: E731
    print(f"거리 {best:.3f} · BGE {rr[0]['rerank']:6.2f} · 벡터 {mark(rows[-1]['vec']):3} → 2단계 {mark(rows[-1]['rr']):3} · {item['q'][:28]}")

ans = [r for r in rows if r["doc"] is not None]
no = [r for r in rows if r["doc"] is None]
for name, key in (("1단계 벡터", "vec"), ("2단계 혼합+재정렬", "rr")):
    print(f"{name}: 1위 {sum(r[key][0] == r['doc'] for r in ans)}/{len(ans)} · 상위3 {sum(r['doc'] in r[key] for r in ans)}/{len(ans)}")
print(f"BGE 1위 점수: 자료 있음 최소 {min(r['score'] for r in ans):.2f} / 자료 없음 최대 {max(r['score'] for r in no):.2f}")
print("\n보류 규칙 후보 (답변해야 할 것 답변 / 보류해야 할 것 보류)")
for label, rule in (
    ("거리 ≤ 0.13", lambda r: r["dist"] <= 0.13),
    ("BGE ≥ 0", lambda r: r["score"] >= 0),
    ("BGE ≥ -1", lambda r: r["score"] >= -1),
    ("BGE ≥ -2", lambda r: r["score"] >= -2),
    ("거리 ≤ 0.13 그리고 BGE ≥ -1", lambda r: r["dist"] <= 0.13 and r["score"] >= -1),
    ("거리 ≤ 0.13 그리고 BGE ≥ 0", lambda r: r["dist"] <= 0.13 and r["score"] >= 0),
):
    print(f"  {label:26}: {sum(rule(r) for r in ans)}/{len(ans)} · {sum(not rule(r) for r in no)}/{len(no)}")
