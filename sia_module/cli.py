import argparse
import time

from .private_session import cleanup_stale_tests
from .session import history_path, open_session
from .self_memory import thought_history


def chat(conversation):
    while True:
        user_input = input("나: ").strip()
        if user_input.lower() == "exit":
            return
        if user_input.lower() == "reset":
            conversation.reset()
            print("대화 기록 초기화 완료")
            continue
        if not user_input:
            continue
        started = time.perf_counter()
        answer = conversation.reply(user_input)
        print(f"시아: {answer}")
        print(f"응답 시간: {time.perf_counter() - started:.2f}초")
        conversation.maintain()
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", action="store_true", help="Load the trained Sia adapter")
    parser.add_argument("--no-memory", action="store_true", help="장기 기억 없이 실행")
    parser.add_argument("--thoughts", nargs="?", const="", metavar="TOPIC",
                        help="모델을 실행하지 않고 시아의 생각 변화 이력 조회")
    args = parser.parse_args()
    if args.thoughts is not None:
        found = False
        for entry in thought_history(history_path(), args.thoughts):
            print(entry)
            found = True
        if not found:
            print("해당하는 자기 기억이 없습니다.")
        return
    cleanup_stale_tests()
    try:
        with open_session(
            use_lora=args.lora,
            use_memory=not args.no_memory,
            on_status=lambda message: print(message, flush=True),
        ) as (conversation, opening):
            print("준비 완료", flush=True)
            print()
            print("exit: 종료 / reset: 대화 초기화")
            print(f"시아: {opening}", flush=True)
            print()
            chat(conversation)
    except (EOFError, KeyboardInterrupt):
        print()
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
