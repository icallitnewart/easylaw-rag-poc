"""검색한 청크를 근거로 Claude가 답하게 합니다 (월요일 05_first_rag.py 흐름).

1. 질문으로 상위 TOP_K 청크를 찾습니다.
2. 1위 거리가 MAX_DISTANCE를 넘으면 Claude를 부르지 않고 "자료에 없어요."로 보류합니다.
3. 아니면 청크에 번호를 붙여 프롬프트에 넣고, Claude가 그 자료만 보고 답하게 합니다.
4. 답 아래에 근거 청크의 원문 링크와 출처(법제처)를 붙입니다.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402
from anthropic import Anthropic, DefaultHttpxClient  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from rag.search import search  # noqa: E402

MODEL = "claude-haiku-4-5"
TOP_K = 3
MAX_DISTANCE = 0.13  # eval/run.py로 정한 값: 자료 있음 최대 0.124 / 자료 없음 최소 0.138
NO_ANSWER = "자료에 없어요."
ATTRIBUTION = "출처: 법제처 「찾기 쉬운 생활법령정보」(easylaw.go.kr)"

SYSTEM = f"""당신은 생활법령 안내 도우미입니다. 사용자의 질문에 <자료> 안의 내용만 근거로 한국어로 답합니다.

- 자료에 있는 내용만 쓰고, 자료에 없는 사실·숫자·절차를 지어내지 않습니다.
- 문장 끝에 근거가 된 자료 번호를 [1], [2]처럼 붙입니다.
- 자료로 질문에 답할 수 없으면 다른 말 없이 정확히 "{NO_ANSWER}"라고만 답합니다.
- 3~6문장으로 핵심만 답하고, 필요하면 짧은 목록을 씁니다.
- 구체적인 사건의 법률 판단이 필요해 보이면 마지막에 전문가 상담을 권합니다."""


def build_prompt(question, hits):
    blocks = [
        f'<자료 번호="{n}" 제목="{h["heading"]}">\n{h["text"]}\n</자료>'
        for n, h in enumerate(hits, start=1)
    ]
    return "<자료 목록>\n" + "\n".join(blocks) + "\n</자료 목록>\n\n질문: " + question


def call_claude(prompt):
    load_dotenv(ROOT / ".env")
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise SystemExit(".env에 ANTHROPIC_API_KEY를 입력해 주세요.")
    # 교안과 같이 키는 프록시를 거치지 않고 Anthropic 공식 주소에만 보냅니다.
    with DefaultHttpxClient(trust_env=False, follow_redirects=False) as http:
        client = Anthropic(api_key=key, base_url="https://api.anthropic.com", http_client=http)
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.AuthenticationError:
            raise SystemExit("API 키가 올바르지 않습니다. .env의 ANTHROPIC_API_KEY를 확인해 주세요.")
        except anthropic.RateLimitError:
            raise SystemExit("요청 한도를 넘었습니다. 잠시 후 다시 시도해 주세요.")
        except anthropic.APIStatusError as e:
            raise SystemExit(f"API 오류 ({e.status_code}): {e.message}")
        except anthropic.APIConnectionError:
            raise SystemExit("Anthropic API에 연결하지 못했습니다. 네트워크를 확인해 주세요.")
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    return text, response.usage


def answer(question, k=TOP_K):
    """결과: {question, hits, held(보류 여부), prompt, answer, usage}"""
    hits = search(question, k)
    result = {"question": question, "hits": hits, "held": False, "prompt": None, "usage": None}
    if not hits or hits[0]["distance"] > MAX_DISTANCE:
        # 1위도 멀면 Claude를 부르기 전에 멈춥니다.
        return {**result, "held": True, "answer": NO_ANSWER}
    prompt = build_prompt(question, hits)
    text, usage = call_claude(prompt)
    return {**result, "prompt": prompt, "answer": text, "usage": usage}


def declined(result):
    """보류했거나, Claude가 자료로 답할 수 없다고 판단했는지 ("자료에 없어요."로 시작)."""
    return result["held"] or result["answer"].startswith(NO_ANSWER)


def sources(result):
    """답변에 붙일 출처 목록. 같은 세부 항목(URL)에서 온 자료 번호는 [1·2]처럼 묶습니다."""
    groups = {}
    for n, h in enumerate(result["hits"], start=1):
        groups.setdefault(h["url"], {"numbers": [], "title": h["heading"].rsplit(" > ", 1)[0]})
        groups[h["url"]]["numbers"].append(str(n))
    return [f"[{'·'.join(g['numbers'])}] {g['title']}\n    {url}" for url, g in groups.items()]

