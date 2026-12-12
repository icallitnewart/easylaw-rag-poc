"""Vercel 함수: /api/ask

GET  /api/ask  → {"categories": [...], "needs_code": true|false}
POST /api/ask  {"question": "...", "category": "...", "code": "..."}
     → LangGraph 단계가 끝날 때마다 JSON 한 줄씩 보냅니다 (NDJSON).
       {"step": "retrieve", ...} {"step": "generate", ...} ... {"step": "done", ...}

Vercel에서는 재정렬(BGE)을 끄고(RERANK=0), 모델은 /tmp/models에 받아 해시를 확인합니다.
접속 비밀번호: 환경 변수 ACCESS_CODE가 있으면 요청의 code와 같아야 합니다.
"""

import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

os.environ.setdefault("RERANK", "0")
if os.environ.get("VERCEL"):
    os.environ.setdefault("MODEL_DIR", "/tmp/models")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.answer import ATTRIBUTION, sources  # noqa: E402
from rag.graph import QUALIFY_DISTANCE, RERANK, TOP_K  # noqa: E402
from rag.graph import app as graph  # noqa: E402
from rag.search import categories  # noqa: E402

MAX_QUESTION = 300  # 글자 수 제한: 긴 입력으로 토큰 비용이 커지지 않게


def brief(h):
    """화면에 보낼 청크 요약 (본문 전체는 보내지 않음)."""
    return {
        "heading": h["heading"], "url": h["url"],
        "rrf": round(h["rrf"], 4), "vector_rank": h.get("vector_rank"), "bm25_rank": h.get("bm25_rank"),
        **({"rerank": round(h["rerank"], 2)} if "rerank" in h else {}),
    }


def event(node, state):
    if node == "retrieve":
        return {"step": node, "candidates": [brief(h) for h in state["candidates"]],
                "best_distance": round(state["best_distance"], 3)}
    if node == "rerank":
        return {"step": node, "reranked": [brief(h) for h in state["reranked"]]}
    if node == "generate":
        return {"step": node, "usage": state["usage"], "prompt": state["prompt"]}
    return {"step": node}


class handler(BaseHTTPRequestHandler):
    def send_json(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send_json(200, {
            "categories": categories(), "needs_code": bool(os.environ.get("ACCESS_CODE")),
            "rerank": RERANK, "qualify_distance": QUALIFY_DISTANCE, "top_k": TOP_K, "attribution": ATTRIBUTION,
        })

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self.send_json(400, {"error": "요청 형식이 올바르지 않습니다."})
        expected = os.environ.get("ACCESS_CODE", "")
        if expected and not hmac.compare_digest(str(body.get("code", "")).encode(), expected.encode()):
            return self.send_json(401, {"error": "접속 비밀번호가 맞지 않습니다."})
        question = str(body.get("question", "")).strip()
        if not question:
            return self.send_json(400, {"error": "질문을 입력해 주세요."})
        if len(question) > MAX_QUESTION:
            return self.send_json(400, {"error": f"질문은 {MAX_QUESTION}자 이내로 입력해 주세요."})
        category = body.get("category") or None
        if category and category not in categories():
            return self.send_json(400, {"error": "알 수 없는 분야입니다."})

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(obj):
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        state = {"question": question, "category": category}
        try:
            for update in graph.stream(state, stream_mode="updates"):
                for node, output in update.items():
                    state.update(output)
                    send(event(node, state))
        except SystemExit as e:  # rag/answer.py는 API 오류를 SystemExit 메시지로 알립니다
            return send({"step": "error", "error": str(e)})
        except Exception as e:  # noqa: BLE001
            print("ask 실패:", repr(e), file=sys.stderr)
            return send({"step": "error", "error": "처리 중 오류가 났습니다. 잠시 후 다시 시도해 주세요."})
        held = state.get("held_by")
        send({
            "step": "done", "held_by": held, "answer": state.get("answer"),
            "hits": [{"heading": h["heading"], "url": h["url"]} for h in state.get("hits") or []],
            "sources": sources(state) if not held else [],
        })
