"""청크를 E5로 임베딩해 data/rag.sqlite3에 저장합니다. 실행할 때마다 처음부터 다시 만듭니다.

- documents: 생활법령 문서 10건 (출처·분야·기준일)
- chunks: 청크 본문과 384차원 float32 벡터(BLOB)
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ingest.chunk import DOCS_DIR, build_chunks, passage  # noqa: E402
from models import embed  # noqa: E402
from rag.db import DB_PATH, connect  # noqa: E402

BATCH = 64

SCHEMA = """
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS documents;
CREATE TABLE documents (
    id INTEGER PRIMARY KEY, title TEXT, category TEXT, url TEXT,
    license TEXT, based_on TEXT, extracted_at TEXT
);
CREATE TABLE chunks (
    id TEXT PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id),
    item_key TEXT, kind TEXT, heading TEXT, text TEXT, url TEXT,
    vector BLOB
);
CREATE INDEX chunks_document ON chunks(document_id);
"""


def main():
    chunks = build_chunks()
    print(f"청크 {len(chunks)}개 임베딩 시작 (배치 {BATCH})", flush=True)
    vectors, started = [], time.time()
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        # 문서 쪽에는 E5 규칙대로 passage:를 붙입니다. 질문 쪽은 query:를 붙입니다.
        vectors.extend(embed([f"passage: {passage(c)}" for c in batch]))
        done = start + len(batch)
        print(f"  {done}/{len(chunks)} · {time.time() - started:.0f}초", flush=True)

    DB_PATH.parent.mkdir(exist_ok=True)
    with connect(readonly=False) as db:
        db.executescript(SCHEMA)
        for path in sorted(DOCS_DIR.glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc["id"], doc["title"], doc["category"], doc["url"],
                 doc["license"], doc["based_on"], doc["extracted_at"]),
            )
        db.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(c["id"], c["document_id"], c["item_key"], c["kind"], c["heading"], c["text"], c["url"], v)
             for c, v in zip(chunks, vectors, strict=True)],
        )
        n_doc = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        n_chunk, size = db.execute("SELECT COUNT(*), MIN(length(vector)) FROM chunks").fetchone()
    print(f"저장 완료: {DB_PATH.name} · 문서 {n_doc}건 · 청크 {n_chunk}개 · 벡터 {size // 4}차원")


if __name__ == "__main__":
    main()
