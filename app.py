"""생활법령 RAG · Streamlit 화면 (목요일 07_streamlit.py 흐름)

    .venv/bin/streamlit run app.py

질문 → LangGraph(retrieve → qualify → rerank → generate/hold) → 답변 · 근거 원문 · 검색 과정
"""

import pandas as pd
import streamlit as st

from rag.answer import ATTRIBUTION, sources
from rag.graph import MIN_RERANK, QUALIFY_DISTANCE, ask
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
EXAMPLES = [
    "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요",
    "친구가 빌려간 300만원을 안 갚는데 간단하게 소송하는 방법이 있나요?",
    "전동킥보드 타려면 면허가 필요한가요?",
    "주식 양도소득세는 어떻게 계산하나요?",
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

question = st.text_input("질문", key="question", placeholder="예: 윗집 층간소음 때문에 너무 힘들어요")

if question:
    with st.spinner("검색하고 답변을 만드는 중…"):
        result = ask(question, None if category == "전체" else category)

    held_by = result.get("held_by")
    st.subheader("답변")
    if held_by:
        st.info(HELD_REASON[held_by][0] + " 이 PoC는 생활법령 10개 주제(임대차·실업급여·이혼 등)만 다룹니다.")
    else:
        st.markdown(result["answer"])

    if not held_by:
        st.subheader("근거 원문")
        for line in sources(result):
            label, url = line.split("\n")
            st.markdown(f"- {label} — [원문 보기]({url.strip()})")
        st.caption(ATTRIBUTION)
        if result.get("usage"):
            st.caption(f"토큰 입력 {result['usage']['input']} · 출력 {result['usage']['output']}")

    with st.expander("검색 과정 보기"):
        if held_by:
            st.write(f"보류 이유: {HELD_REASON[held_by][1]}")
        st.write(f"벡터 1위 코사인 거리: **{result['best_distance']:.3f}** (qualify 기준 ≤ {QUALIFY_DISTANCE})")
        rows = result.get("reranked") or result.get("candidates") or []
        if rows:
            st.dataframe(pd.DataFrame([{
                "BGE": round(h["rerank"], 2) if "rerank" in h else None,
                "RRF": round(h["rrf"], 4),
                "벡터 순위": h["vector_rank"],
                "BM25 순위": h["bm25_rank"],
                "청크": h["heading"],
            } for h in rows]), hide_index=True, width="stretch")
        if result.get("prompt"):
            st.text_area("Claude에 보낸 입력", result["prompt"], height=200)
