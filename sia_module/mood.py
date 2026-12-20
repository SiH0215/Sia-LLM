"""Continuous mood. The stored snapshot decays on read, including time offline."""
from datetime import datetime
from time import time
from typing import NamedTuple

from .database import saved_state

BASE = (0., 50., 70.)
TAGS = {
    "pleased": (2, 1, 1), "excited": (4, 5, -1), "sad": (-1, -1, 0),
    "angry": (-3, 3, -2), "shame": (1, 2, -1), "surprised": (0, 3, -1),
    "teasing": (2, 2, 0), "contempt": (-3, 0, -1),
}
EVENTS = {
    "play": (4, 3, 1), "debate": (1, 5, 0), "repair": (4, -1, 6),
    "shared": (3, 1, 2), "promise": (2, 0, 2), "deceit": (-4, 1, -4),
    "hostile": (-5, 2, -4), "praise": (4, 1, 2), "concern": (0, -3, 2),
    "conflict": (-4, 3, -4),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS mood_state(
    id INTEGER PRIMARY KEY CHECK(id=1), updated REAL, v REAL, a REAL, s REAL,
    dv REAL, da REAL, ds REAL, tag TEXT, streak INTEGER
);
"""


class Mood(NamedTuple):
    updated: float = 0
    values: tuple = BASE
    trend: tuple = (0., 0., 0.)
    tag: str = ""
    streak: int = 0

    def at(self, now=None):
        now = time() if now is None else now
        seconds = max(0, now - self.updated)
        decay = 2 ** (-seconds / 1800)
        values = tuple(b + (v-b)*decay for b, v in zip(BASE, self.values))
        trend = tuple(d * 2 ** (-seconds / 600) for d in self.trend)
        return Mood(now, values, trend, self.tag, self.streak if seconds < 600 else 0)

    def shift(self, delta, scale=1.):
        values = tuple(min(100., max(low, v + scale*d))
                       for low, v, d in zip((-100., 0., 0.), self.values, delta))
        trend = tuple(d + new - old for d, new, old in zip(self.trend, values, self.values))
        return self._replace(values=values, trend=trend)

    def react(self, tag, now=None):
        state = self.at(now)
        n = state.streak + 1 if tag == state.tag else 1
        return state.shift(TAGS.get(tag, (0, 0, 0)), 1/n)._replace(tag=tag, streak=n)

    def prompt(self):
        state = self.at()
        parts = [f"{name} {v:.1f}({d:+.1f})" for name,v,d in
                 zip(("쾌감도", "활성도", "안정도"), state.values, state.trend)]
        return ("\n내적 상태: " + ", ".join(parts) +
                ". 괄호는 최근 변화. 쾌감도 -100~100 불쾌→즐거움, 나머지 0~100 차분→활발, 예민→안정. "
                "대화 맥락을 우선하고 말투와 장난 강도에 은근히 반영해. 수치는 말하지 마.")

    def save(self, db):
        db.execute("INSERT OR REPLACE INTO mood_state VALUES(1,?,?,?,?,?,?,?,?,?)",
                   (self.updated, *self.values, *self.trend, self.tag, self.streak))


def current(db):
    row = db.execute("SELECT updated,v,a,s,dv,da,ds,tag,streak FROM mood_state").fetchone()
    return Mood(row[0],row[1:4],row[4:7],row[7],row[8]) if row else Mood()


def saved_mood(path):
    return saved_state(path, current, Mood)


def apply_events(db, events, rows):
    state = current(db).at()
    for turn, kind in events:
        age = max(0, state.updated - datetime.fromisoformat(rows[turn-1][4]).timestamp())
        state = state.shift(EVENTS[kind], 2 ** (-age / 1800))
    if events:
        state.save(db)
