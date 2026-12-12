"""2단계 RAG를 LangGraph로 잇습니다 (목요일 04_graph.py, 화요일 06_langgraph.py 흐름).

retrieve ─▶ qualify? ─예─▶ rerank ─▶ 점수 충분? ─예─▶ generate ─▶ END
               └아니오─▶ hold ◀──────────┘아니오            (Claude가 '자료에 없어요'라고 하면 held_by=llm)

- retrieve: 벡터 + BM25 후보를 RRF로 합침 (분야 필터 선택)
- qualify : 벡터 1위 거리가 QUALIFY_DISTANCE 이하인지 (아주 먼 질문은 재정렬 없이 보류)
- rerank  : BGE로 후보를 다시 채점, 1위 점수가 MIN_RERANK 미만이면 보류
- generate: 재정렬 상위 TOP_K 청크로 Claude 답변

RERANK=0 (Vercel 배포): BGE는 메모리(약 2.9GB)가 커서 빼고 retrieve → qualify(거리 ≤ 0.13) → generate.
  RRF 상위 TOP_K 청크로 답하고, 애매한 질문은 Claude의 '자료에 없어요' 판단에 맡깁니다.

python rag/graph.py "질문" [--category 분야]
"""

import os
import sys
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.graph import END, START, StateGraph  # noqa: E402

from rag.answer import NO_ANSWER, build_prompt, call_claude  # noqa: E402
from rag.search import hybrid_search, rerank  # noqa: E402

TOP_K = 3
RERANK = os.environ.get("RERANK", "1") != "0"
# 재정렬이 있으면 1단계(0.13)보다 느슨하게: 애매한 질문은 BGE가 한 번 더 판단
# 재정렬이 없으면 eval/run.py 기준 0.13 (자료 있음 최대 0.120 / 자료 없음 최소 0.118·다음 0.134)
QUALIFY_DISTANCE = 0.15 if RERANK else 0.13
MIN_RERANK = 0.0         # eval/compare.py: 자료 있음 최소 0.37 / 자료 없음 최대 -4.71 (상가 권리금 제외)


class State(TypedDict, total=False):
    question: str
    category: str | None
    candidates: list
    best_distance: float
    reranked: list
    hits: list
    prompt: str
    answer: str
    held_by: str | None  # distance / rerank / llm / None(답변함)
    usage: dict


def retrieve(state):
    candidates, best = hybrid_search(state["question"], category=state.get("category"))
    out = {"candidates": candidates, "best_distance": best if best is not None else 1.0}
    if not RERANK:
        out["hits"] = candidates[:TOP_K]
    return out


def qualify(state):
    if not (state["candidates"] and state["best_distance"] <= QUALIFY_DISTANCE):
        return "hold_distance"
    return "rerank" if RERANK else "generate"


def rerank_node(state):
    reranked = rerank(state["question"], state["candidates"])
    return {"reranked": reranked, "hits": reranked[:TOP_K]}


def enough(state):
    return "generate" if state["reranked"][0]["rerank"] >= MIN_RERANK else "hold_rerank"


def generate(state):
    prompt = build_prompt(state["question"], state["hits"])
    text, usage = call_claude(prompt)
    return {
        "prompt": prompt,
        "answer": text,
        "held_by": "llm" if text.startswith(NO_ANSWER) else None,
        "usage": {"input": usage.input_tokens, "output": usage.output_tokens},
    }


def hold_distance(state):
    return {"answer": NO_ANSWER, "held_by": "distance", "hits": []}


def hold_rerank(state):
    return {"answer": NO_ANSWER, "held_by": "rerank", "hits": []}


def build():
    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("hold_distance", hold_distance)
    g.add_edge(START, "retrieve")
    if RERANK:
        g.add_node("rerank", rerank_node)
        g.add_node("hold_rerank", hold_rerank)
        g.add_conditional_edges("retrieve", qualify, {"rerank": "rerank", "hold_distance": "hold_distance"})
        g.add_conditional_edges("rerank", enough, {"generate": "generate", "hold_rerank": "hold_rerank"})
        g.add_edge("hold_rerank", END)
    else:
        g.add_conditional_edges("retrieve", qualify, {"generate": "generate", "hold_distance": "hold_distance"})
    g.add_edge("generate", END)
    g.add_edge("hold_distance", END)
    return g.compile()


app = build()


def ask(question, category=None):
    return app.invoke({"question": question, "category": category or None})


if __name__ == "__main__":
    args = sys.argv[1:]
    category = None
    if "--category" in args:
        i = args.index("--category")
        category = args[i + 1]
        args = args[:i] + args[i + 2:]
    question = " ".join(args) or "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요"
    result = ask(question, category)
    print(f"질문: {question}" + (f" (분야: {category})" if category else ""))
    print(f"벡터 1위 거리 {result['best_distance']:.3f}")
    for n, h in enumerate(result.get("reranked", [])[:5], start=1):
        print(f"  {n}. BGE {h['rerank']:6.2f} · {h['heading'][:60]}")
    reason = {"distance": f"거리 > {QUALIFY_DISTANCE}", "rerank": f"BGE < {MIN_RERANK}",
              "llm": "Claude가 자료로 답할 수 없다고 판단"}.get(result.get("held_by"))
    print(f"\n[답변]{' (보류: ' + reason + ')' if reason else ''}\n{result['answer']}")
