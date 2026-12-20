"""Per-turn clock context. Storage is UTC, the desktop displays Korean time."""
import re
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
PERIODS = ((3, "심야"), (6, "새벽"), (9, "아침"), (12, "오전"),
           (14, "점심"), (18, "오후"), (22, "저녁"), (24, "밤"))


def period(now):
    return next(name for end, name in PERIODS if now.hour < end)


def wrap_up(text, now):
    """Only guard unambiguous standalone sign-offs, never override a request."""
    compact = re.sub(r"[\s.!~…ㅋㅎㅠㅜ]+", "", text)
    return bool(re.fullmatch(
        r"(?:시아야)?(?:나도?|난)?(?:이제|슬슬|그만)*(?:자야겠다|잘게|잘래|자러갈게|자러간다|잘자|내일보자)",
        compact
    ) or (now.hour < 6 and re.fullmatch(
        r"(?:시아야)?(?:나도?|난)?(?:너무|진짜|좀|많이|이제)*(?:피곤하다|피곤해|피곤하네|졸려|졸리다|졸리네)",
        compact
    )))


def elapsed(start, end):
    minutes = max(0, int((end - start).total_seconds() // 60))
    days, minutes = divmod(minutes, 1440)
    hours, minutes = divmod(minutes, 60)
    return " ".join(f"{n}{unit}" for n, unit in
                    ((days, "일"), (hours, "시간"), (minutes, "분")) if n) or "1분 미만"


class SessionClock:
    def __init__(self, db, session_id, use_memory):
        start, = db.execute("SELECT started_at FROM sessions WHERE id=?", (session_id,)).fetchone()
        self.start = datetime.fromisoformat(start)
        self.last_user = self.last_end = None
        if use_memory:
            last, = db.execute("""
                SELECT MAX(ended_at) FROM sessions WHERE id < ? AND ended_at <= ?
            """, (session_id, start)).fetchone()
            prev = db.execute("""
                SELECT created_at FROM messages WHERE session_id < ?
                AND role='user' AND memory_processed != 3 ORDER BY id DESC LIMIT 1
            """, (session_id,)).fetchone()
            self.last_user = datetime.fromisoformat(prev[0]) if prev else None
            self.last_end = datetime.fromisoformat(last) if last else None

    def context(self, *, opening=False, now=None):
        now = (now or datetime.now(KST)).astimezone(KST)
        season = ("겨울", "봄", "여름", "가을")[now.month % 12 // 3]
        day = "월화수목금토일"[now.weekday()]
        facts = [f"한국 {now:%Y-%m-%d} {day}요일 {now:%H:%M} {season} {period(now)}",
                 "세션 경과 " + elapsed(self.start, now)]
        if self.last_user:
            facts.append("직전 사용자 발화 후 " + elapsed(self.last_user, now))
        if self.last_end:
            facts.append("직전 종료 후 " + elapsed(self.last_end, now))
        rule = "시간은 필요할 때만 언급하고 생활 패턴은 단정하지 마."
        if opening:
            if now.hour < 6:
                rule += " 늦은 시각이니 질문이나 대화 권유 없이 짧게 인사해."
        else:
            rule += " 취침·작별 의사에는 붙잡거나 질문하거나 새 화제를 꺼내지 말고 짧게 배웅해."
            if now.hour < 6:
                rule += " 피곤하거나 졸리다고 하면 쉬도록 배려하고 질문 없이 마무리해."
            rule += " 단, 사용자가 별도로 요청한 일이나 질문에는 먼저 답해."
        return " · ".join(facts) + "\n" + rule
