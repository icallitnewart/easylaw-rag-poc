"""data/raw/의 HTML에서 본문·Q&A 텍스트를 꺼내 data/docs/{id}.json으로 저장합니다.

문서 구조(수요일 01-2 구조 기반 청킹의 재료)를 그대로 남깁니다.
- 문서 1건 = 생활법령 주제 1개 (예: 주택임대차)
- items  = 목차의 세부 항목 (예: 대항력 및 우선변제권 취득)
- sections = 본문의 □ 제목 단위 묶음
- qna = 세부 항목에 딸린 질문·답변

외부 패키지 없이 표준 라이브러리 html.parser만 씁니다.
"""

import json
import re
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DOCS_DIR = ROOT / "data" / "docs"
SOURCES = ROOT / "data" / "sources.json"
LICENSE = "출처: 법제처 「찾기 쉬운 생활법령정보」(easylaw.go.kr) · 공공데이터 정책에 따라 자유 이용, 출처 표기 필요"
BLOCKS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd"}


def norm(text):
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


class BlockParser(HTMLParser):
    """HTML을 (class, 텍스트) 블록 목록으로 바꿉니다. 표는 한 행을 '셀 | 셀' 한 줄로 만듭니다."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.buf = []
        self.cls = ""
        self.skip = 0          # script/style 안
        self.cell = None       # 표 칸 안의 글자
        self.row = None        # 표 한 행의 칸들

    def flush(self):
        text = norm("".join(self.buf))
        if text:
            self.blocks.append((self.cls, text))
        self.buf, self.cls = [], ""

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag == "tr":
            self.flush()
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "br":
            (self.cell if self.cell is not None else self.buf).append(" ")
        elif tag in BLOCKS and self.cell is None:
            self.flush()
            self.cls = dict(attrs).get("class") or ""

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1
        elif tag in ("td", "th") and self.cell is not None:
            self.row.append(norm("".join(self.cell)))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            cells = [c for c in self.row if c]
            if cells:
                self.blocks.append(("table-row", " | ".join(cells)))
            self.row = None
        elif tag in BLOCKS and self.cell is None:
            self.flush()
        elif tag in ("td", "th"):
            pass
        elif self.cell is not None and tag in BLOCKS:
            self.cell.append(" ")

    def handle_data(self, data):
        if self.skip:
            return
        (self.cell if self.cell is not None else self.buf).append(data)

    def close(self):
        super().close()
        self.flush()
        return self.blocks


def blocks_of(fragment):
    parser = BlockParser()
    parser.feed(fragment)
    return parser.close()


def parse_body(fragment):
    """본문을 □ 제목(plv1) 단위 섹션으로 나눕니다."""
    sections = []
    current = {"heading": "", "lines": []}
    for cls, text in blocks_of(fragment):
        if text in ("content",):
            continue
        if "plv1" in cls.split():
            if current["lines"] or current["heading"]:
                sections.append(current)
            current = {"heading": text.lstrip("□ ").strip(), "lines": []}
        else:
            current["lines"].append(text)
    if current["lines"] or current["heading"]:
        sections.append(current)
    return [{"heading": s["heading"], "text": "\n".join(s["lines"])} for s in sections if s["lines"]]


def parse_qna(fragment):
    cards = []
    for card in re.findall(r'<article class="qa_card".*?</dl>', fragment, re.S):
        title = re.search(r"<h6>(.*?)</h6>", card, re.S)
        question = re.search(r"<dt>.*?<span>Q\.</span>(.*?)</dt>", card, re.S)
        answer = re.search(r'<div class="qa_answer">(.*)</dd>', card, re.S)
        cards.append({
            "title": norm(re.sub(r"<[^>]+>", " ", title.group(1))) if title else "",
            "q": norm(re.sub(r"<[^>]+>", " ", question.group(1))) if question else "",
            "a": "\n".join(text for _, text in blocks_of(answer.group(1))) if answer else "",
        })
    return [c for c in cards if c["q"] and c["a"]]


def extract(src):
    folder = RAW_DIR / str(src["id"])
    toc = json.loads((folder / "toc.json").read_text(encoding="utf-8"))
    items, dates = [], set()
    for item in toc["items"]:
        meta = json.loads((folder / f"{item['key']}.meta.json").read_text(encoding="utf-8"))
        if meta.get("based_on"):
            dates.add(meta["based_on"])
        body = (folder / f"{item['key']}.body.html").read_text(encoding="utf-8")
        qna_path = folder / f"{item['key']}.qna.html"
        qna = qna_path.read_text(encoding="utf-8") if qna_path.exists() else ""
        items.append({
            "key": item["key"],
            "part": item["part"],
            "title": item["title"],
            "url": meta["url"],
            "sections": parse_body(body),
            "qna": parse_qna(qna),
        })
    return {
        "id": src["id"],
        "title": src["title"],
        "category": src["category"],
        "url": toc["url"],
        "license": LICENSE,
        "based_on": max(dates) if dates else None,
        "extracted_at": date.today().isoformat(),
        "items": items,
    }


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for src in json.loads(SOURCES.read_text(encoding="utf-8")):
        folder = RAW_DIR / str(src["id"])
        toc_path = folder / "toc.json"
        keys = [i["key"] for i in json.loads(toc_path.read_text(encoding="utf-8"))["items"]] if toc_path.exists() else []
        if not keys or any(not (folder / f"{k}.meta.json").exists() for k in keys):
            print(f"[{src['id']}] {src['title']} · 원본이 다 받아지지 않아 건너뜀 (fetch.py 먼저 실행)")
            continue
        doc = extract(src)
        path = DOCS_DIR / f"{src['id']}.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        n_sec = sum(len(i["sections"]) for i in doc["items"])
        n_qna = sum(len(i["qna"]) for i in doc["items"])
        chars = sum(len(s["text"]) for i in doc["items"] for s in i["sections"])
        print(f"[{src['id']}] {src['title']} · 항목 {len(doc['items'])} · 섹션 {n_sec} · Q&A {n_qna} · 본문 {chars:,}자")


if __name__ == "__main__":
    main()
