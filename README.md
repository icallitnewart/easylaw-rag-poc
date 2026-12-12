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
    V --> T{"1위 거리 ≤ 0.13?"}
    T -- 아니오 --> H["자료에 없어요."]
    T -- 예 --> P["프롬프트 = 근거 청크 + 질문"] --> L["Claude Haiku 4.5"] --> A["답변 + 출처 URL"]
  end
```

### 2단계 · LangGraph 흐름 (`rag/graph.py`)

```mermaid
flowchart LR
  Q["질문<br/>(분야 필터 선택)"] --> R["retrieve<br/>벡터 20 + BM25 20<br/>→ RRF 상위 8"]
  R --> Q1{"qualify<br/>벡터 1위 거리 ≤ 0.15?"}
  Q1 -- 아니오 --> H1["hold: 자료에 없어요."]
  Q1 -- 예 --> K["rerank<br/>BGE 재정렬"]
  K --> Q2{"BGE 1위 ≥ 0?"}
  Q2 -- 아니오 --> H2["hold: 자료에 없어요."]
  Q2 -- 예 --> G["generate<br/>상위 3개 → Claude Haiku 4.5"]
  G --> A["답변 + 근거 원문<br/>(Claude가 '자료에 없어요'면 held_by=llm)"]
  A & H1 & H2 --> UI["Streamlit 화면 (app.py)"]
```

## SQLite 스키마

- `documents(id, title, category, url, license, based_on, extracted_at)` · 10건
- `chunks(id, document_id, item_key, kind, heading, text, url, vector BLOB)` · 2,018개, 384차원 float32
  - `kind`: `body`(본문 □ 섹션) / `qna`(질문·답변 한 쌍)
  - `heading`: `문서 > 편 > 세부 항목 > 섹션` 경로. 임베딩과 프롬프트에 본문과 함께 넣습니다.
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
.venv/bin/python -m pip install --no-deps --only-binary :all: --require-hashes -r requirements-local.txt
npm ci --ignore-scripts
```

- `requirements-local.txt`의 해시는 macOS arm64 wheel 기준입니다. `requirements.txt`는 Vercel(리눅스 x86_64·aarch64) 배포용입니다.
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

## 실행 · 청킹·임베딩·저장

```bash
.venv/bin/python ingest/chunk.py   # 청크 통계와 겹침 예시 (저장 안 함)
.venv/bin/python ingest/store.py   # data/rag.sqlite3 다시 만들기 (약 5분)
.venv/bin/python rag/search.py "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요"
```

| 설정 | 값 | 이유 |
|---|---|---|
| 기본 단위 | 본문 □ 섹션, Q&A 한 쌍 | 문서 구조 기반 청킹 |
| `MAX_CHARS` | 500 | 이보다 긴 단위만 다시 자름 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 400 / 100 | 줄 경계 우선, 줄이 길면 단어 경계에서 겹침 |
| 근거 | E5 입력 한도 384토큰 | 800/500일 때 90개가 잘려 측정 후 낮춤 → 잘리는 청크 0개 (최대 368토큰) |

검색 확인(1위 코사인 거리): 보증금 반환 0.103, 권고사직 실업급여 0.098, 층간소음 0.088, 전동킥보드 면허 0.082 → 모두 맞는 문서·항목. 자료에 없는 '목성까지 거리'는 0.165로, 보류 임계값을 0.13 근처에서 평가 질문으로 보정할 예정입니다.

## 실행 · 질문하기 (1단계 완성)

`.env`에 `ANTHROPIC_API_KEY`를 넣은 뒤 실행합니다.

```bash
.venv/bin/python ask.py "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요"
.venv/bin/python ask.py --show-prompt "질문"   # Claude에 보낸 입력까지 보기
.venv/bin/python ask.py                        # 대화형
.venv/bin/python eval/run.py                   # 검색 평가 (Claude 호출 없음)
```

| 단계 | 동작 |
|---|---|
| 검색 | 질문을 `query:`로 임베딩 → 코사인 거리 상위 3개 청크 |
| 1차 보류 | 1위 거리 > `MAX_DISTANCE`(0.13)이면 Claude를 부르지 않고 "자료에 없어요." |
| 답변 | 청크 3개에 번호를 붙여 Claude Haiku 4.5(`claude-haiku-4-5`)에 전달, 자료만 근거로 `[1]`처럼 인용하며 답변 |
| 2차 보류 | 자료로 답할 수 없으면 Claude가 "자료에 없어요."로 시작 → 근거를 붙이지 않음 |
| 출처 | 근거 청크의 세부 항목 URL(같은 항목은 `[1·2]`로 묶음) + 법제처 출처 표기 |

**평가 결과** (1단계 당시 `eval/questions.json` 18문항: 자료 있음 13 · 자료 없음 5. 2단계에서 상가 권리금 문항 추가)
- 검색: 기대 문서 1위 12/13, 상위 3위 안 13/13
- 1위 거리: 자료 있음 최대 0.124 / 자료 없음 최소 0.138 → 임계값 0.13에서 18/18 맞게 구분 (간격이 좁아 질문을 늘려 재보정 필요)
- 같은 분야지만 자료에 없는 질문(예: 상가 권리금, 거리 0.119)은 1차를 통과해도 Claude가 2차에서 "자료에 없어요."로 답함

## 실행 · 2단계 (혼합 검색 · 재정렬 · LangGraph · Streamlit)

```bash
.venv/bin/python rag/search.py --hybrid "질문"          # RRF 후보와 BGE 점수
.venv/bin/python rag/graph.py "질문" [--category 분야]   # LangGraph 한 번 실행
.venv/bin/python eval/compare.py                         # 1단계 vs 2단계 비교 (Claude 호출 없음)
.venv/bin/streamlit run app.py                           # 화면: http://127.0.0.1:8501
```

| 구성 | 구현 | 교안 |
|---|---|---|
| BM25 | `rag/bm25.py` · 어절을 두 글자씩 겹쳐 자름 · 표준 라이브러리로 구현(`rank-bm25` 미사용) | 수 02 |
| RRF | `hybrid_search()` · 벡터 20 + BM25 20, `1/(60+순위)` 합산 → 상위 8 | 수 03 |
| 재정렬 | `rerank()` · `bge-reranker-v2-m3` ONNX (화요일 `models.py`) | 수 04 |
| 분야 필터 | `documents.category` JOIN (벡터·BM25 모두) | 수 06 · 목 03 |
| 그래프 | `rag/graph.py` · retrieve → qualify → rerank → generate / hold | 목 04 |
| 화면 | `app.py` · 분야 선택, 예시 질문(주제별 10 + 보류 3), 답변 속 [n] 원문 링크, 검색 과정 ①~④ 실시간 표시 | 목 07 |

**평가 결과** (`eval/compare.py`, 19문항: 자료 있음 13 · 자료 없음 6, Claude 호출 없음)

| 방식 | 기대 문서 1위 | 상위 3위 | 답할 질문 답변 | 보류할 질문 보류 | 검색 시간 |
|---|---|---|---|---|---|
| 1단계 벡터만 (거리 ≤ 0.13) | 12/13 | 13/13 | 13/13 | 5/6 | 0.6초 |
| 혼합 검색(RRF)만 | 13/13 | 13/13 | — | — | 0.7초 |
| 혼합 + 재정렬, 후보 5개 | 13/13 | 13/13 | **12/13** | 5/6 | 약 6초 |
| **혼합 + 재정렬, 후보 8개 (채택)** | **13/13** | 13/13 | **13/13** | 5/6 | 약 8.5초 |

- 혼합 검색: 1단계가 놓친 '빌려준 돈 소송' 질문을 바로잡음. 벡터 5위 · BM25 1위였던 소액사건재판 Q&A가 1위로 (추가 비용 0.1초)
- 재정렬: 이 19문항에서는 순위를 더 올리지 못함(RRF만으로 13/13). 대신 **보류 판단**이 안정적
  - 벡터 거리: 답할 질문 최대 0.124 vs 보류할 질문 최소 0.138 → 간격 0.014
  - BGE 1위 점수: 답할 질문 최소 0.37 vs 보류할 질문 최대 -4.71 → 간격 5점 이상 → 보류 기준 BGE ≥ 0
- 후보 5개: 재정렬이 7.8초 → 5.2초로 빨라지지만, '옷 반품 기간' 질문이 잘못 보류됨. 답이 담긴 문단이 RRF 6~8위에 있어 잘려 나가 BGE 1위 점수가 1.24 → -1.68로 떨어짐. 그래서 **후보 8개 유지**
- '상가 권리금'처럼 분야는 맞지만 자료에 없는 질문은 BGE도 관련 있다고 봄(1.55) → Claude의 2차 판단으로 보류
- 한계: 문항이 19개뿐이라 기준값(거리 0.15, BGE 0)은 질문을 늘려 다시 맞춰야 함

**속도** (질문 1개, 이 PC 기준)

| 단계 | 시간 |
|---|---|
| E5 질문 임베딩 + 벡터 검색(2,018청크) | 0.6초 |
| BM25 검색 | 0.1초 |
| BGE 재정렬 8개 | 15.5초(2스레드) → **7.8초(8스레드)** |
| Claude Haiku 4.5 답변 | 수 초 |

- 가장 느린 건 BGE 재정렬입니다. 모델이 크고(약 5억 7천만 매개변수) wasm으로 실행되기 때문입니다. 문서 수와는 거의 상관없습니다.
- `infer.cjs`의 스레드 수를 2 → 8로 올렸습니다(`ORT_THREADS`로 변경 가능, 12스레드는 7.5초로 차이 작음, 점수는 동일).
- 더 줄이는 방법(미적용): 본문을 200자로 잘라 재정렬하면 절반으로 줄지만 순위가 바뀔 수 있어 평가가 필요함 · `onnxruntime-node`로 교체는 새 패키지 설치 점검이 필요함

## 배포 · Vercel (재정렬 없는 배포판)

Vercel 무료(Hobby) 함수는 메모리 2GB라 BGE 재정렬(최대 약 2.9GB)을 뺀 배포판을 올립니다. 로컬 Streamlit 앱은 그대로 BGE를 씁니다.

```mermaid
flowchart LR
  B["브라우저<br/>public/index.html"] -- "POST /api/ask" --> F["api/ask.py<br/>(Python 함수)"]
  F --> G["LangGraph (RERANK=0)<br/>retrieve → qualify(거리 ≤ 0.13) → generate / hold"]
  G --> D[("data/rag.sqlite3<br/>함수와 함께 배포")]
  G --> M["E5 (onnxruntime)<br/>첫 실행 때 /tmp/models에 받고 SHA-256 확인"]
  G --> C["Claude Haiku 4.5"]
  F -- "단계별 JSON 한 줄씩 (NDJSON)" --> B
```

| 항목 | 로컬 (Streamlit) | Vercel |
|---|---|---|
| 화면 | `app.py` | `public/index.html` (프레임워크 없음) |
| 재정렬 | BGE (node `infer.cjs`) | 없음 → 보류는 거리 ≤ 0.13 + Claude 판단 |
| E5 | Python `onnxruntime` | 같음 |
| 의존성 | `requirements-local.txt` (macOS arm64) | `requirements.txt` (리눅스 x86_64·aarch64, 54개, 약 294MB) |
| 접속 제한 | 없음 (127.0.0.1) | 환경 변수 `ACCESS_CODE`가 있으면 비밀번호 필요, 질문 300자 제한 |

- E5를 node(onnxruntime-web)에서 Python onnxruntime으로 바꾸면서 벡터가 아주 조금 달라져(코사인 거리 최대 0.003) DB를 다시 만들었습니다. 다시 평가한 결과: 벡터 1위 13/13, 거리 ≤ 0.13 기준 답변 13/13 · 보류 5/6 (상가 권리금 0.118은 Claude가 보류), 2단계(BGE) 결과는 그대로.
- 로컬에서 배포판 시험: `.venv/bin/python scripts/vercel_local.py` → http://127.0.0.1:8600
- `.vercelignore`로 Streamlit `app.py`, node 파일, 수집·평가 코드는 올리지 않습니다 (`app.py`가 있으면 Vercel이 진입점으로 오해할 수 있음).

**배포 순서**
1. GitHub에 푸시
2. vercel.com → Add New → Project → 이 레포 Import (Framework Preset: Other)
3. Environment Variables: `ANTHROPIC_API_KEY`, `ACCESS_CODE`(공개 링크에서 다른 사람이 내 키로 질문하지 않도록)
4. Deploy → 빌드 로그에서 Python 3.13과 `requirements.txt` 설치 확인
5. 첫 질문은 모델(약 129MB)을 받느라 몇 초 더 걸립니다

**의존성 메모**
- `orjson` 3.13.0은 고쳐진 버전이 없는 취약점 4건(PYSEC-2026-4403~4406)이 있지만 `langgraph-sdk`가 import 시 요구해 사용자 결정으로 설치했습니다. 패치가 나오면 교체합니다.
- Streamlit 사용 통계 전송은 꺼 두었습니다(`.streamlit/config.toml`).

`data/raw/`는 커밋하지 않고, 추출 결과 `data/docs/`만 커밋합니다.
