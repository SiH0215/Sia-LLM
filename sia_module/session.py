"""Shared startup, first greeting and memory lifecycle for CLI and desktop."""

import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from datetime import datetime
from .time_context import KST

from .conversation import Conversation
from .gemma import GemmaConnectionError, gemma_server, warm_up, complete
from .history import open_history, read_history
from .relationship_prompt import guidance
from .memory import list_memories, load_dialogue_preference, open_memory, remember_pending
from .reset_data import reset_data
from .relationship import Relationship
from .private_session import test_storage


PROMPT_PATH = Path(__file__).resolve().parents[1] / "SYSTEMPROMPT.md"
STORAGE = PROMPT_PATH.parent / "memory_DB"
EMBEDDINGS = PROMPT_PATH.parent / ".cache" / "embeddings"
OPENING_REQUEST = "새 대화가 시작됐어. 시아가 먼저 말을 걸 차례야."
OPENING_TAGS = {"default", "pleased", "excited", "teasing", "surprised",
                "shame", "sad", "angry", "contempt"}


def generate_opening(conversation):
    prompt = conversation.system_prompt + conversation.mood_prompt()
    if conversation.relationship is not None:
        scores = conversation.relationship.scores
        levels = ", ".join(f"{name} {score:.1f}" for name, score in
                           zip(("친밀도", "신뢰도", "호감도", "유대감"), scores))
        prompt += f"\n내부 관계지표(-100~+100, 0 중립): {levels}. " + guidance(scores)
    prompt += (
        "\n지금은 첫인사 차례다. 친밀도는 장난의 정도, 신뢰도는 솔직함, "
        "호감도는 반가움, 유대감은 익숙함에 반영해. 지표나 숫자를 말하지 마. "
        "자기소개 없이 짧은 한두 문장으로 먼저 말을 걸어. "
        "상대의 근황이나 과거 대화를 지어내지 마."
    )
    now = datetime.now(KST)
    prompt += "\n" + conversation.clock.context(opening=True, now=now)
    answer = complete(conversation.url, [
        {"role": "system", "content": prompt},
        {"role": "user", "content": OPENING_REQUEST},
    ], max_tokens=96, temperature=0.85, top_p=0.9, top_k=40, repeat_penalty=1.05)
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("첫인사가 비어 있습니다.")
    tag = re.match(r"^\s*\[([\w-]+)\]", answer)
    if not tag:
        return "[default] " + answer
    if tag[1] not in OPENING_TAGS:
        return "[default]" + answer[tag.end():]
    return answer


def history_path():
    return STORAGE / "sia.sqlite3"


def reset_saved_data():
    reset_data(STORAGE)


def chat_history(*, before=None):
    return read_history(history_path(), before=before)


@contextmanager
def open_session(
    *, use_lora=False, use_memory=True, on_status=print, on_warning=print,
    on_memories=None, stop_event=None, on_relationship=lambda scores: None, greet=True,
    on_mood=lambda state: None, test_mode=False, on_database=None,
):
    def publish_memories(memory):
        if on_memories is not None and memory is not None:
            try:
                on_memories(list_memories(memory))
            except Exception as error:
                on_warning(f"저장된 장기 기억을 불러오지 못했습니다. {error}")

    system_prompt = PROMPT_PATH.read_text(encoding="utf-8-sig").partition("\n[RAG]\n")[0].strip()
    if not system_prompt:
        raise RuntimeError(f"시스템 프롬프트가 비어 있습니다. {PROMPT_PATH}")

    on_status("Gemma 모델 로딩 중...")
    with ExitStack() as stack:
        storage = STORAGE
        if test_mode:
            on_status("테스트용 진행도 복사 중...")
            storage = stack.enter_context(test_storage(STORAGE, use_memory))
        database = storage / "sia.sqlite3"
        history = stack.enter_context(open_history(database))
        if on_database:
            on_database(database)
        history.allow_memory = use_memory
        history.on_mood = on_mood
        session_id = stack.enter_context(history.session())
        url = stack.enter_context(gemma_server(use_lora=use_lora, stop_event=stop_event,
                                               save_error_log=not test_mode))
        on_status("시아 프롬프트 준비 중...")
        if not greet:
            warm_up(url, [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": OPENING_REQUEST},
            ])
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError()
        memory = None
        dialogue_preference = None
        if use_memory:
            try:
                on_status("장기 기억 준비 중...")
                memory = stack.enter_context(open_memory(url, storage / "mem0", EMBEDDINGS))
                remember_pending(memory, history, session_id, previous=True)
            except Exception as error:
                on_warning(f"장기 기억 준비 중 오류가 발생했습니다. {error}")
            if memory is not None:
                try:
                    dialogue_preference = load_dialogue_preference(memory)
                except Exception as error:
                    on_warning(f"대화 취향을 불러오지 못했습니다. {error}")
        connection_lost = False
        conversation = None
        relation = None
        try:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError()
            publish_memories(memory)
            conversation = Conversation(
                url, history, session_id, system_prompt, memory,
                dialogue_preference=dialogue_preference, on_warning=on_warning,
            )
            if use_memory:
                relation = Relationship(history.connection, url, on_relationship, on_warning)
                conversation.relationship = relation
                relation.on_mood = on_mood
                relation.flush(final=True)
            opening = None
            if greet:
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError()
                on_status("시아가 첫인사를 준비하는 중...")
                try:
                    opening = generate_opening(conversation)
                except GemmaConnectionError:
                    raise
                except (ValueError, RuntimeError, TimeoutError) as error:
                    on_warning(f"첫인사를 건너뜁니다. {error}")
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError()
                if opening is not None:
                    conversation.greet(OPENING_REQUEST, opening)
            if conversation.search is not None:
                on_status("과거 대화 검색 준비 중...")
                try:
                    before = history.connection.execute("SELECT COALESCE(MAX(id),0)+1 FROM messages").fetchone()[0]
                    conversation.search.backfill(before, stop_event)
                except InterruptedError:
                    raise
                except Exception as error:
                    on_warning(f"대화 색인 생성을 다음 검색으로 미룹니다. {error}")
            yield conversation, opening
        except GemmaConnectionError:
            connection_lost = True
            raise
        finally:
            persist = not test_mode and not connection_lost
            if relation and persist:
                on_status("관계지표 정리 중...")
                relation.flush(final=True)
            if memory is not None and persist:
                try:
                    if history.pending(session_id, limit=1).fetchone():
                        on_status("장기 기억 정리 중...")
                        remember_pending(memory, history, session_id)
                        publish_memories(memory)
                except Exception as error:
                    on_warning(f"장기 기억 저장을 다음 실행으로 미룹니다. {error}")
            if conversation and conversation.self_memory and persist:
                on_status("시아의 자기 기억 정리 중...")
                conversation.self_memory.flush(final=True)
