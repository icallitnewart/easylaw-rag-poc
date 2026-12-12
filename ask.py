"""생활법령 RAG에 질문합니다.

    .venv/bin/python ask.py "전세 계약이 끝났는데 집주인이 보증금을 안 돌려줘요"
    .venv/bin/python ask.py --show-prompt "질문"   # Claude에 보낸 입력도 출력
    .venv/bin/python ask.py                        # 질문을 계속 입력받는 모드
"""

import sys

from rag.answer import ATTRIBUTION, MAX_DISTANCE, NO_ANSWER, answer, declined, sources


def show(question, show_prompt=False):
    result = answer(question)
    print(f"\n질문: {question}")
    print("\n[검색 결과]")
    for n, h in enumerate(result["hits"], start=1):
        print(f"  {n}. 거리 {h['distance']:.3f} · {h['heading']}")
    if result["held"]:
        print(f"\n1위 거리 {result['hits'][0]['distance']:.3f} > 임계값 {MAX_DISTANCE} → Claude를 부르지 않고 보류")
        print(f"\n[답변]\n{NO_ANSWER}")
        return result
    if show_prompt:
        print(f"\n[Claude에 보낸 입력]\n{result['prompt']}")
    print(f"\n[답변]\n{result['answer']}")
    if declined(result):
        print("\n(Claude가 검색된 자료로는 답할 수 없다고 판단해 근거를 붙이지 않았습니다)")
    else:
        print("\n[근거 원문]")
        print("\n".join(sources(result)))
        print(ATTRIBUTION)
    u = result["usage"]
    print(f"\n(토큰 입력 {u.input_tokens} · 출력 {u.output_tokens})")
    return result


def main():
    args = sys.argv[1:]
    show_prompt = "--show-prompt" in args
    question = " ".join(a for a in args if a != "--show-prompt").strip()
    if question:
        show(question, show_prompt)
        return
    print("생활법령 RAG · 질문을 입력하세요 (빈 줄이면 종료)")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            break
        if not question:
            break
        show(question, show_prompt)


if __name__ == "__main__":
    main()
