"""data/docs/*.json을 검색 단위 청크로 나눕니다.

- 구조 기반(수요일 01-2): 본문은 □ 섹션 하나, Q&A는 질문·답변 한 쌍을 청크 하나로 둡니다.
- 길이 기반(월요일 00_chunk_overlap): MAX_CHARS를 넘는 섹션만 CHUNK_SIZE / CHUNK_OVERLAP으로 다시 자릅니다.
  가능하면 줄(문단) 경계에서 자르고, 앞 청크 끝 줄 일부를 다음 청크 첫머리에 겹쳐 넣습니다.
- 모든 청크 앞에 '문서 > 편 > 세부 항목 > 섹션' 경로를 붙여, 조각 하나만 읽어도 맥락을 알 수 있게 합니다.

실행하면 청크 통계와 예시를 출력합니다: python ingest/chunk.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "docs"

MAX_CHARS = 500      # 이보다 긴 섹션만 다시 자릅니다. (E5 최대 384토큰을 넘지 않도록 측정해 정함)
CHUNK_SIZE = 400     # 한 청크 본문의 최대 글자 수
CHUNK_OVERLAP = 100  # 이웃 청크가 겹치는 글자 수(줄 단위로 맞춤)


def split_long_line(line, size, overlap):
    """줄 하나가 size보다 길면 글자 단위로 자릅니다 (00_chunk_overlap.py와 같은 방식)."""
    step = size - overlap
    return [line[start:start + size] for start in range(0, max(len(line) - overlap, 1), step)]


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """줄 경계를 지키며 size 이하로 묶고, 앞 청크 끝의 overlap 글자 안쪽 줄들을 다음 청크에 겹칩니다."""
    lines = []
    for line in text.split("\n"):
        lines.extend(split_long_line(line, size, overlap) if len(line) > size else [line])

    chunks, current = [], []
    for line in lines:
        if current and len("\n".join(current + [line])) > size:
            chunks.append("\n".join(current))
            carry = []
            for prev in reversed(current):  # 끝에서부터 overlap 안에 드는 줄만 가져옵니다.
                if len("\n".join([prev] + carry)) > overlap:
                    break
                carry.insert(0, prev)
            if not carry:  # 마지막 줄이 overlap보다 길면 그 줄 끝 overlap 글자를 단어 경계에서 잘라 겹칩니다.
                tail = current[-1][-overlap:]
                carry = [tail[tail.find(" ") + 1:] if " " in tail else tail]
            current = carry
        current.append(line)
    if current:
        chunks.append("\n".join(current))
    return chunks


def pieces(text):
    return [text] if len(text) <= MAX_CHARS else split_text(text)


def build_chunks():
    chunks = []
    for path in sorted(DOCS_DIR.glob("*.json"), key=lambda p: int(p.stem)):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for item in doc["items"]:
            base = [doc["title"], item["part"], item["title"]]
            units = [("body", s["heading"], s["text"]) for s in item["sections"]]
            for qa in item["qna"]:
                units.append(("qna", f"Q&A · {qa['title']}", qa))
            for n, (kind, heading, content) in enumerate(units):
                path_text = " > ".join(p for p in base + [heading] if p)
                if kind == "qna":
                    # 답변이 길면 답변만 자르고, 질문은 조각마다 반복해 붙입니다.
                    texts = [f"Q. {content['q']}\nA. {a}" for a in pieces(content["a"])]
                else:
                    texts = pieces(content)
                for m, text in enumerate(texts):
                    chunks.append({
                        "id": f"{doc['id']}:{item['key']}:{kind}{n}.{m}",
                        "document_id": doc["id"],
                        "item_key": item["key"],
                        "kind": kind,
                        "heading": path_text,
                        "text": text,
                        "url": item["url"],
                    })
    return chunks


def passage(chunk):
    """임베딩·답변 프롬프트에 넣을 청크 본문 (경로 + 내용)."""
    return f"{chunk['heading']}\n{chunk['text']}"


if __name__ == "__main__":
    chunks = build_chunks()
    lengths = sorted(len(passage(c)) for c in chunks)
    by_kind = {k: sum(c["kind"] == k for c in chunks) for k in ("body", "qna")}
    print(f"청크 {len(chunks)}개 (본문 {by_kind['body']} · Q&A {by_kind['qna']})")
    print(f"길이(경로 포함) 최소 {lengths[0]} · 중앙값 {lengths[len(lengths) // 2]} · 최대 {lengths[-1]}자")
    multi = {c["id"].rsplit(".", 1)[0] for c in chunks if not c["id"].endswith(".0")}
    print(f"{MAX_CHARS}자를 넘어 다시 자른 단위: {len(multi)}개 → 조각 {sum(c['id'].rsplit('.', 1)[0] in multi for c in chunks)}개")
    sample = next(c for c in chunks if c["id"].endswith(".1"))
    prev = next(c for c in chunks if c["id"] == sample["id"][:-1] + "0")
    print(f"\n[겹침 예시] {prev['id']} 끝 → {sample['id']} 시작")
    print("…" + prev["text"][-150:])
    print("---")
    print(sample["text"][:150] + "…")
