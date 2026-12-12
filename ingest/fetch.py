"""생활법령 10건의 목차·본문·Q&A를 내려받아 data/raw/에 저장합니다.

- 주제 첫 페이지에서 목차(편 → 세부 항목)를 읽습니다.
- 세부 항목마다 상세 페이지를 열어 본문 iframe 주소와 Q&A 영역만 잘라 저장하고,
  iframe 본문을 따로 받습니다.
- 이미 받은 파일은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어서 받습니다.

외부 패키지 없이 표준 라이브러리만 씁니다.
"""

import html
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.json"
RAW_DIR = ROOT / "data" / "raw"
BASE = "https://www.easylaw.go.kr"
DETAIL = BASE + "/CSP/csp1/lifeLawDetail/getLifeLawDetail.do?csmfldSeq={id}&csmfldClsfSeq={clsf}"
DELAY = 1.0  # 요청 사이 대기(초). 사이트에 부담을 주지 않도록 둡니다.
HEADERS = {"User-Agent": "Mozilla/5.0 (rag-poc study)"}


def get(url):
    time.sleep(DELAY)
    with urlopen(Request(url, headers=HEADERS), timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def clean(fragment):
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", fragment))).strip()


def parse_toc(page):
    """목차에서 편 이름과 세부 항목(편-장-절 번호, 제목)을 읽습니다."""
    start = page.find('id="lawDetailToc"')
    toc = page[start:page.find("</aside>", start)]
    parts = {}
    for m in re.finditer(r'id="btn_lnbCcf(\d+)".*?<span>(.*?)</span>', toc, re.S):
        parts[m.group(1)] = clean(m.group(2))
    items = []
    pattern = r'href="[^"]*itrfldNo=(\d+)&amp;itritmNo=(\d+)&amp;itrrlNo=(\d+)#lawContent"[^>]*>(.*?)</a>'
    for m in re.finditer(pattern, toc, re.S):
        fld, itm, rl, title = m.groups()
        items.append({"key": f"{fld}-{itm}-{rl}", "part": parts.get(fld, ""), "title": clean(title)})
    return items


def content_parts(page):
    """상세 페이지에서 본문 iframe 주소, Q&A 영역, 작성 기준일을 꺼냅니다."""
    frame = re.search(r'class="law_static_content_frame"\s+src="([^"]+)"', page)
    qna = ""
    start = page.find('id="lawAccQna"')
    if start != -1:
        end = page.find("조회", start)  # Q&A 아래 '조회 수' 표시 직전까지
        qna = page[start:end]
    based = re.search(r"이 정보는 (\d{4}-\d{2}-\d{2}) 기준", page)
    return (
        urljoin(BASE, html.unescape(frame.group(1))) if frame else None,
        qna,
        based.group(1) if based else None,
    )


def fetch_source(src):
    out = RAW_DIR / str(src["id"])
    out.mkdir(parents=True, exist_ok=True)
    toc_path = out / "toc.json"
    base_url = DETAIL.format(**src)
    if toc_path.exists():
        toc = json.loads(toc_path.read_text(encoding="utf-8"))
    else:
        items = parse_toc(get(base_url))
        if not items:
            raise RuntimeError(f"{src['title']}: 목차를 찾지 못했습니다")
        toc = {"source": src, "url": base_url, "items": items}
        toc_path.write_text(json.dumps(toc, ensure_ascii=False, indent=2), encoding="utf-8")

    for item in toc["items"]:
        body_path = out / f"{item['key']}.body.html"
        meta_path = out / f"{item['key']}.meta.json"
        if body_path.exists() and meta_path.exists():
            continue
        fld, itm, rl = item["key"].split("-")
        url = f"{base_url}&itrfldNo={fld}&itritmNo={itm}&itrrlNo={rl}"
        frame_url, qna, based = content_parts(get(url))
        (out / f"{item['key']}.qna.html").write_text(qna, encoding="utf-8")
        body_path.write_text(get(frame_url) if frame_url else "", encoding="utf-8")
        meta_path.write_text(json.dumps(
            {"url": url, "frame_url": frame_url, "based_on": based}, ensure_ascii=False),
            encoding="utf-8")
    return len(toc["items"])


def main():
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    only = set(sys.argv[1:])  # 특정 id만 받으려면 인자로 넘깁니다.
    for src in sources:
        if only and str(src["id"]) not in only:
            continue
        print(f"[{src['id']}] {src['title']} 수집 중", flush=True)
        count = fetch_source(src)
        print(f"[{src['id']}] {src['title']} · 세부 항목 {count}개 완료", flush=True)


if __name__ == "__main__":
    main()
