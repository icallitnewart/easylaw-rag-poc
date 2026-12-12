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

**평가 결과** (`eval/questions.json` 18문항: 자료 있음 13 · 자료 없음 5)
- 검색: 기대 문서 1위 12/13, 상위 3위 안 13/13
- 1위 거리: 자료 있음 최대 0.124 / 자료 없음 최소 0.138 → 임계값 0.13에서 18/18 맞게 구분 (간격이 좁아 질문을 늘려 재보정 필요)
- 같은 분야지만 자료에 없는 질문(예: 상가 권리금, 거리 0.119)은 1차를 통과해도 Claude가 2차에서 "자료에 없어요."로 답함

`data/raw/`는 커밋하지 않고, 추출 결과 `data/docs/`만 커밋합니다.
