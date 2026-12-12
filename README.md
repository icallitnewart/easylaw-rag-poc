# easylaw-rag-poc

찾기쉬운 생활법령정보(easylaw.go.kr) 공개 안내문 10건을 SQLite 벡터DB에 넣고, 질문과 관련된 청크를 근거로 답하는 로컬 RAG PoC입니다. week2 RAG 실습(청킹 · 임베딩 · sqlite-vec 검색 · 혼합 검색 · 리랭크 · LangGraph)의 개념을 실제 공공데이터에 적용합니다.

| 구성 | 선택 |
|---|---|
| 문서 | 생활법령정보 안내문 10건 (출처·라이선스는 수집 후 아래에 기록) |
| 벡터DB | SQLite + `sqlite-vec` |
| 임베딩 | `multilingual-e5-small` ONNX (로컬, API 키 불필요) |
| 답변 | Claude Haiku 4.5 (`ANTHROPIC_API_KEY`) |

## 진행 단계

- **1단계 · 기본 RAG (CLI)**: 수집 → 구조 기반 청킹 → E5 임베딩 → SQLite 저장 → 벡터 검색 → 임계값 보류 → Claude 답변 + 출처
- **2단계 · 검색 고도화**: BM25 + 벡터 → RRF → BGE 리랭크, 분야 메타데이터 필터, LangGraph 분기, Streamlit 화면

## 구성 및 흐름도

```mermaid
flowchart TB
  subgraph Ingest["색인 (1회)"]
    S["sources.json<br/>생활법령 10건"] --> F["fetch.py<br/>HTML 저장"] --> X["extract.py<br/>제목·섹션 추출"]
    X --> C["chunk.py<br/>구조 기반 + size/overlap"] --> E1["E5 임베딩<br/>passage:"]
    E1 --> DB[("rag.sqlite3<br/>documents · chunks+vector")]
  end
  subgraph Query["질문 응답"]
    U["사용자 질문"] --> E2["E5 임베딩<br/>query:"] --> V["sqlite-vec<br/>코사인 거리 Top-K"]
    DB --> V
    V --> T{"1위 거리 ≤ 임계값?"}
    T -- 아니오 --> H["자료에 없어요."]
    T -- 예 --> P["프롬프트 = 근거 청크 + 질문"] --> L["Claude Haiku 4.5"] --> A["답변 + 출처 URL"]
  end
```

### 2단계 검색 확장

```mermaid
flowchart LR
  Q["질문"] --> R{"분야 필터<br/>documents JOIN"}
  R --> B["BM25 후보"] & V["벡터 후보"]
  B & V --> F["RRF 통합"] --> Q2{"qualify<br/>근거 있음?"}
  Q2 -- 예 --> K["BGE 리랭크"] --> G["Claude 답변 + 출처"]
  Q2 -- 아니오 --> H["hold: 자료에 없어요."]
  G & H --> UI["Streamlit 화면"]
```

## SQLite 스키마

- `documents(id, title, url, category, license, fetched_at)`
- `chunks(id, document_id, seq, heading, text, vector BLOB)` · 384차원 float32

## 데이터 출처·라이선스

수집 후 기록합니다.
