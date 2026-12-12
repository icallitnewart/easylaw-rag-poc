"""BM25 키워드 검색 (수요일 02_bm25.py와 같은 개념, 표준 라이브러리로 구현).

- 토큰: 어절마다 두 글자씩 겹쳐 자릅니다. '식용유' → '식용', '용유'. 한 글자 어절은 그대로 둡니다.
  형태소 분석기 없이도 '보증금을'과 '보증금'이 '보증', '증금'을 공유해 맞물립니다.
- 점수: BM25(k1=1.5, b=0.75). 질문 토큰이 청크에 자주 나올수록, 전체 청크에서 드물수록,
  청크가 짧을수록 점수가 높습니다.
"""

import math
import re
from collections import Counter
from functools import lru_cache

from rag.db import connect

K1 = 1.5
B = 0.75
WORD = re.compile(r"[0-9A-Za-z가-힣]+")


def tokenize(text):
    tokens = []
    for word in WORD.findall(text.lower()):
        if len(word) == 1:
            tokens.append(word)
        else:
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


class BM25:
    def __init__(self, ids, texts):
        self.ids = ids
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter(token for d in self.docs for token in d)
        n = len(self.docs)
        self.idf = {t: math.log((n - c + 0.5) / (c + 0.5) + 1) for t, c in df.items()}

    def scores(self, query):
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        result = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                f = doc.get(t)
                if f:
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * length / self.avg))
            result.append(s)
        return result

    def top(self, query, k, allowed=None):
        """점수가 0보다 큰 청크를 높은 순으로 k개. allowed가 있으면 그 id 안에서만 고릅니다."""
        ranked = [
            (s, i) for i, s in zip(self.ids, self.scores(query))
            if s > 0 and (allowed is None or i in allowed)
        ]
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return ranked[:k]


@lru_cache(maxsize=1)
def index():
    """DB의 청크로 BM25 색인을 한 번 만들고 재사용합니다 (경로 + 본문)."""
    with connect() as db:
        rows = db.execute("SELECT id, heading || ' ' || text FROM chunks ORDER BY id").fetchall()
    return BM25([r[0] for r in rows], [r[1] for r in rows])
