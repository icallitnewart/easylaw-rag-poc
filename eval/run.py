"""평가 질문으로 검색 정확도와 보류 임계값을 확인합니다. Claude를 호출하지 않습니다.

- 자료에 있는 질문(doc 지정): 기대 문서가 1위 / 상위 3위 안에 드는지
- 자료에 없는 질문(doc=null): 1위 거리가 얼마나 먼지
- 두 그룹의 1위 거리를 나란히 보고, 보류 임계값 후보별 정확도를 출력합니다.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.search import search  # noqa: E402

questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
rows = []
for item in questions:
    hits = search(item["q"], k=3)
    docs = [int(h["id"].split(":")[0]) for h in hits]
    rows.append({**item, "top1": hits[0]["distance"], "docs": docs, "heading": hits[0]["heading"]})

print("질문별 결과")
for r in rows:
    mark = "자료없음" if r["doc"] is None else ("1위" if r["docs"][0] == r["doc"] else "3위내" if r["doc"] in r["docs"] else "실패")
    print(f"  {r['top1']:.3f} · {mark:5} · {r['q'][:30]:32} → {r['heading'][:45]}")

answerable = [r for r in rows if r["doc"] is not None]
unanswerable = [r for r in rows if r["doc"] is None]
print(f"\n검색 정확도: 1위 {sum(r['docs'][0] == r['doc'] for r in answerable)}/{len(answerable)} · "
      f"상위3 {sum(r['doc'] in r['docs'] for r in answerable)}/{len(answerable)}")
print(f"1위 거리: 자료 있음 최대 {max(r['top1'] for r in answerable):.3f} / 자료 없음 최소 {min(r['top1'] for r in unanswerable):.3f}")

print("\n임계값 후보 (거리 ≤ 임계값이면 답변, 넘으면 보류)")
for t in (0.11, 0.12, 0.13, 0.14, 0.15):
    ok_ans = sum(r["top1"] <= t for r in answerable)
    ok_hold = sum(r["top1"] > t for r in unanswerable)
    print(f"  {t:.2f}: 답변해야 할 질문 {ok_ans}/{len(answerable)} 답변 · 보류해야 할 질문 {ok_hold}/{len(unanswerable)} 보류")
