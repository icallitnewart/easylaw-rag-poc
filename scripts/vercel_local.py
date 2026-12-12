"""Vercel 배포판을 로컬에서 시험: public/ 정적 파일 + /api/ask 함수 (RERANK=0)

    .venv/bin/python scripts/vercel_local.py   # http://127.0.0.1:8600
"""

import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.ask import handler as Api  # noqa: E402


class Local(Api, SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] == "/api/ask":
            return Api.do_GET(self)
        return SimpleHTTPRequestHandler.do_GET(self)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8600), partial(Local, directory=str(ROOT / "public")))
    print("http://127.0.0.1:8600", flush=True)
    server.serve_forever()
