"""생활법령 RAG · Streamlit 화면 (목요일 07_streamlit.py 흐름)

    .venv/bin/streamlit run app.py

질문 → LangGraph(retrieve → qualify → rerank → generate/hold) → 답변 · 근거 원문
검색 과정은 graph.stream()으로 노드가 끝날 때마다 바로 화면에 표시합니다.
"""

import re

import pandas as pd
import streamlit as st

from rag.answer import ATTRIBUTION, sources
from rag.graph import MIN_RERANK, QUALIFY_DISTANCE, TOP_K
from rag.graph import app as graph
from rag.search import categories

# 보류 이유: 사용자에게 보여 줄 설명 + 검색 과정에 남길 기술적 이유
HELD_REASON = {
    "distance": ("질문과 비슷한 내용을 수집한 생활법령 10건에서 찾지 못했어요.",
                 f"벡터 1위 거리가 {QUALIFY_DISTANCE}보다 멀어 재정렬 전에 멈췄습니다."),
    "rerank": ("비슷한 단어가 든 문단은 있었지만, 질문에 답이 되는 내용은 아니었어요.",
               f"재정렬(BGE) 1위 점수가 {MIN_RERANK}보다 낮아 Claude를 부르지 않았습니다."),
    "llm": ("관련 문단을 찾았지만, Claude가 그 내용만으로는 답할 수 없다고 판단했어요.",
            "Claude 답변이 '자료에 없어요.'로 시작했습니다."),
}
# 수집한 10개 주제마다 하나씩 + 보류되는 질문 (eval/questions.json에서 골라 줄임)
EXAMPLES = [
    "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요",
    "회사에서 권고사직 당했는데 실업급여 받을 수 있나요?",
    "협의이혼하려면 법원에 몇 번 가야 하나요?",
    "온라인으로 산 옷을 반품하고 싶은데 언제까지 가능한가요?",
    "강아지 키우면 동물등록 꼭 해야 하나요?",
    "친구가 빌려간 300만원을 안 갚는데 간단하게 소송하는 방법이 있나요?",
    "전동킥보드 타려면 면허가 필요한가요?",
    "혼자 사는 사람이 받을 수 있는 지원에는 뭐가 있나요?",
    "인터넷 댓글로 저를 비방한 사람을 처벌할 수 있나요?",
    "윗집 층간소음 때문에 너무 힘들어요. 어디에 신고하나요?",
]
HOLD_EXAMPLES = [
    "목성까지 거리는 얼마인가요?",                 # 거리로 보류
    "주식 양도소득세는 어떻게 계산하나요?",          # BGE 점수로 보류
    "상가 임대차에서 권리금은 어떻게 보호받나요?",    # Claude가 보류
]

st.set_page_config(page_title="생활법령 RAG", page_icon="⚖️", layout="centered")
# 다시 실행하는 동안 Streamlit은 이전 요소를 흐리게(data-stale="true") 남겨 둡니다.
# 로딩 중에 이전 답변이 보이지 않도록 숨깁니다.
st.html("<style>[data-stale='true'] { display: none !important; }</style>")
st.title("생활법령 RAG PoC")
st.caption("찾기 쉬운 생활법령정보 10건 · 벡터+BM25 혼합 검색 → BGE 재정렬 → Claude Haiku 4.5")


@st.cache_data
def load_categories():
    return categories()


with st.sidebar:
    st.subheader("검색 범위")
    category = st.selectbox("분야", ["전체"] + load_categories())
    st.subheader("예시 질문")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state["question"] = example
    st.subheader("자료에 없는 질문 (보류 예시)")
    for example in HOLD_EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state["question"] = example

question = st.text_input("질문", key="question", placeholder="예: 윗집 층간소음 때문에 너무 힘들어요")


def table(hits):
    st.dataframe(pd.DataFrame([{
        **({"BGE": round(h["rerank"], 2)} if "rerank" in h else {}),
        "RRF": round(h["rrf"], 4),
        "벡터 순위": h["vector_rank"] or "—",
        "BM25 순위": h["bm25_rank"] or "—",
        "청크": h["heading"],
    } for h in hits]), hide_index=True, width="stretch")


STEPS = [
    ("retrieve", "① 검색 · 벡터 + BM25 → RRF"),
    ("qualify", "② 근거 확인 · 벡터 거리"),
    ("rerank", "③ 재정렬 · BGE"),
    ("generate", "④ 답변 생성 · Claude Haiku 4.5"),
]
ICON = {"pending": "⬜", "running": "⏳", "done": "✅", "held": "⛔", "skipped": "⏭️"}


def draw_steps(slot, progress):
    """전체 단계 목록을 매번 다시 그립니다. progress[step] = (상태, 설명)"""
    lines = []
    for key, name in STEPS:
        status, note = progress.get(key, ("pending", ""))
        lines.append(f"{ICON[status]} **{name}**" + (f" — {note}" if note else ""))
    slot.markdown("  \n".join(lines))


def show_step(node, state, progress):
    """노드 하나가 끝나면 단계 목록을 갱신하고, 그 단계의 자세한 결과를 아래에 덧붙입니다."""
    if node == "retrieve":
        best = state["best_distance"]
        ok = best <= QUALIFY_DISTANCE
        progress["retrieve"] = ("done", f"후보 {len(state['candidates'])}개")
        progress["qualify"] = ("done" if ok else "held",
                               f"1위 거리 {best:.3f} {'≤' if ok else '>'} {QUALIFY_DISTANCE}")
        if ok:
            progress["rerank"] = ("running", "후보를 다시 채점하는 중…")
        st.markdown("**① 검색 결과** (RRF 순)")
        table(state["candidates"])
    elif node == "rerank":
        top = state["reranked"][0]["rerank"]
        ok = top >= MIN_RERANK
        progress["rerank"] = ("done" if ok else "held", f"1위 점수 {top:.2f} {'≥' if ok else '<'} {MIN_RERANK}")
        if ok:
            progress["generate"] = ("running", f"상위 {TOP_K}개로 답변을 쓰는 중…")
        st.markdown("**③ 재정렬 결과** (BGE 순)")
        table(state["reranked"])
    elif node == "generate":
        u = state["usage"]
        held = state.get("held_by") == "llm"
        progress["generate"] = ("held" if held else "done",
                                ("자료로 답할 수 없다고 판단 · " if held else "") + f"토큰 입력 {u['input']} · 출력 {u['output']}")
        st.text_area("④ Claude에 보낸 입력", state["prompt"], height=150)
    if state.get("held_by"):
        for key, _ in STEPS:
            progress.setdefault(key, ("skipped", "보류로 건너뜀"))
        st.markdown(f"**보류** · {HELD_REASON[state['held_by']][1]}")


def link_citations(answer, hits):
    """답변 속 [1], [2] 같은 자료 번호를 그 청크의 원문 링크로 바꿉니다."""
    def repl(m):
        n = int(m.group(1))
        return f"[[{n}]]({hits[n - 1]['url']} \"{hits[n - 1]['heading']}\")" if 1 <= n <= len(hits) else m.group(0)
    return re.sub(r"\[(\d+)\](?!\()", repl, answer)


if question:
    state = {"question": question, "category": None if category == "전체" else category}
    progress = {"retrieve": ("running", "후보를 찾는 중…")}
    with st.status("검색 과정 보기 · 진행 중…", expanded=True) as status:
        steps_slot = st.empty()
        draw_steps(steps_slot, progress)
        for update in graph.stream(state, stream_mode="updates"):
            for node, output in update.items():
                state.update(output)
                show_step(node, state, progress)
                draw_steps(steps_slot, progress)
        status.update(label="검색 과정 보기 · " + ("보류" if state.get("held_by") else "답변 완료"),
                      state="complete", expanded=False)

    held_by = state.get("held_by")
    st.subheader("답변")
    if held_by:
        st.info(HELD_REASON[held_by][0] + " 이 PoC는 생활법령 10개 주제(임대차·실업급여·이혼 등)만 다룹니다.")
    else:
        st.markdown(link_citations(state["answer"], state["hits"]))
        st.subheader("근거 원문")
        for line in sources(state):
            label, url = line.split("\n")
            st.markdown(f"- {label} — [원문 보기]({url.strip()})")
        st.caption(ATTRIBUTION)
