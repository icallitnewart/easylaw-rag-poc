"""SQLite 연결 도우미: 벡터 거리 함수 cosine_distance를 SQL에 등록합니다.

sqlite-vec의 vec_distance_cosine 대신 파이썬 함수를 등록해
`ORDER BY cosine_distance(vector, ?)`처럼 SQL 안에서 거리순으로 정렬합니다.
"""

import sqlite3
from pathlib import Path

from models import cosine_distance, from_blob

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "rag.sqlite3"


def connect(readonly=True):
    if readonly:
        db = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    else:
        db = sqlite3.connect(DB_PATH)
    db.create_function(
        "cosine_distance", 2,
        lambda a, b: cosine_distance(from_blob(a), from_blob(b)),
        deterministic=True,
    )
    return db
