# easylaw-rag-poc

찾기쉬운 생활법령정보(easylaw.go.kr) 공개 안내문 10건을 SQLite 벡터DB에 넣고, 질문과 관련된 청크를 근거로 답하는 로컬 RAG PoC입니다. week2 RAG 실습(청킹 · 임베딩 · SQLite 벡터 검색 · 혼합 검색 · 리랭크 · LangGraph)의 개념을 실제 공공데이터에 적용합니다.

| 구성 | 선택 |
|---|---|
| 문서 | 생활법령정보 안내문 10건 (출처·라이선스는 수집 후 아래에 기록) |
| 벡터DB | SQLite (벡터는 float32 BLOB, 코사인 거리는 파이썬 함수를 SQL에 등록해 계산) |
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
    U["사용자 질문"] --> E2["E5 임베딩<br/>query:"] --> V["SQLite<br/>cosine_distance Top-K"]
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
- 검색: `ORDER BY cosine_distance(vector, ?)` (`models.cosine_distance`를 `create_function`으로 등록)

## 데이터 출처·라이선스

- 출처: 법제처 [찾기 쉬운 생활법령정보](https://www.easylaw.go.kr)
- 이용 조건: [저작권 정책](https://www.easylaw.go.kr/CSP/csp0/introPolicy/getCopyright.do)에 따라 생활법령은 영리 목적을 포함해 자유롭게 활용할 수 있습니다. **출처를 법제처로 표기**해야 하고, 내용을 위조·변조해 제공하면 안 됩니다. 제3자 저작물은 해당 저작자의 정책을 따릅니다.
- robots.txt: 일반 수집기에 대한 제한 없음 (수집 시 요청 사이 1초 대기)
- 답변에는 항상 원문 세부 항목 URL을 출처로 붙입니다.

| id | 생활법령 | 분야 |
|---|---|---|
| 629 | 주택임대차 | 부동산·임대차 |
| 722 | 실업급여 | 근로·노동 |
| 233 | 이혼 | 가정법률 |
| 835 | 인터넷 쇼핑 | 소비자 |
| 1809 | 반려동물과 생활하기 | 문화·여가생활 |
| 239 | 소액사건재판 | 민형사·소송 |
| 1506 | 전동킥보드 등 운전자 | 교통·운전 |
| 1704 | 1인가구 지원제도 | 복지 |
| 293 | 인터넷 명예훼손 | 정보통신·기술 |
| 1409 | 이웃 간 분쟁 해결 | 환경·에너지 |

문서 1건은 생활법령 주제 하나이고, 목차의 세부 항목마다 본문(□ 제목 단위 섹션)과 Q&A를 담습니다.

## 설치

공급망 점검을 거친 버전·해시만 설치합니다. 설치 스크립트는 실행하지 않습니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --no-deps --only-binary :all: --require-hashes -r requirements.txt
npm ci --ignore-scripts
```

- `requirements.txt`의 해시는 macOS arm64 wheel 기준입니다. 다른 OS에서는 같은 버전으로 해시를 다시 만들어야 합니다.
- `tokenizers`는 로컬 `tokenizer.json`만 읽으므로 `huggingface_hub` 등 의존성을 넣지 않았습니다(`pip check` 경고 1건은 의도한 것).
- **sqlite-vec을 쓰지 않는 이유:** python.org판 macOS Python의 `sqlite3`는 확장 로딩(`enable_load_extension`)을 지원하지 않습니다. 그래서 벡터는 `struct`로 float32 BLOB에 저장하고, 코사인 거리는 파이썬 함수를 SQLite에 등록해 계산합니다. 청크 수천 개 규모에서는 충분히 빠릅니다.
- E5 모델(`Xenova/multilingual-e5-small`, revision 고정)은 첫 실행 때 `.models/`로 내려받습니다. SHA256: tokenizer `0b44a9d7…ebdf4c39`, onnx `f80102d3…6f98c193`.

## 실행 · 데이터 수집

수집·추출은 표준 라이브러리만 씁니다(설치 불필요).

```bash
python3 ingest/fetch.py      # data/raw/{id}/ 에 목차·본문·Q&A HTML 저장 (끊기면 이어받기)
python3 ingest/extract.py    # data/docs/{id}.json 생성
```

python.org에서 받은 macOS용 Python이 `CERTIFICATE_VERIFY_FAILED`를 내면, 검증을 끄지 말고 macOS 키체인 루트 인증서를 PEM으로 내보내 지정합니다.

```bash
security find-certificate -a -p /System/Library/Keychains/SystemRootCertificates.keychain > /tmp/macos-roots.pem
SSL_CERT_FILE=/tmp/macos-roots.pem python3 ingest/fetch.py
```

`data/raw/`는 커밋하지 않고, 추출 결과 `data/docs/`만 커밋합니다.
