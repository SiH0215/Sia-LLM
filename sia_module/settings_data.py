"""Local snapshots. Only Sia's own storage is included."""
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from .database import read_only
from .history import open_history
from .reset_data import verify_local_path, verify_memory_tree


def backups(root):
    directory = root / "backups"
    if not directory.is_dir():
        return []
    verify_local_path(directory)
    return sorted((p for p in directory.glob("Sia-????????-??????-??????")
                   if (p / "complete").is_file()), reverse=True)


def copy_db(source, target):
    with read_only(source, timeout=5) as src:
        if src.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("백업 데이터베이스가 손상되었습니다.")
        if src.execute("SELECT 1 FROM sessions WHERE ended_at IS NULL").fetchone():
            raise RuntimeError("실행 중인 시아 세션을 종료해 주세요.")
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)


def snapshot(root):
    dest = root / "backups"
    dest.mkdir(exist_ok=True)
    verify_local_path(dest)
    target = dest / datetime.now().strftime("Sia-%Y%m%d-%H%M%S-%f")
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        copy_db(root / "sia.sqlite3", stage / "sia.sqlite3")
        if (root / "mem0").exists():
            verify_memory_tree(root / "mem0", root)
            shutil.copytree(root / "mem0", stage / "mem0")
        (stage / "complete").write_text("1", encoding="ascii")
        target.mkdir()
        for item in sorted(stage.iterdir(), key=lambda p: p.name == "complete"):
            item.rename(target / item.name)
    return target


def manage(root, action, source=None):
    root = root.absolute()
    path = root / "sia.sqlite3"
    with open_history(path) as history:
        db = history.connection
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM sessions WHERE ended_at IS NULL").fetchone():
                raise RuntimeError("실행 중인 시아 세션을 종료해 주세요.")
            if action == "history":
                db.execute("INSERT OR REPLACE INTO relation_base SELECT 1,day,scores,earned FROM relation_events ORDER BY answer DESC LIMIT 1")
                db.execute("DELETE FROM messages")
                db.execute("DELETE FROM sessions")
                return "대화 이력을 지웠어요. 장기기억과 관계지표는 유지됩니다."
            if action == "relations":
                for table in ("relation_pending", "relation_events", "relation_base"):
                    db.execute("DELETE FROM " + table)
                return "관계지표를 초기값으로 되돌렸어요."
            if action == "backup":
                return "백업 완료 · " + snapshot(root).name
            if action != "restore" or source not in backups(root):
                raise ValueError("선택한 백업을 찾을 수 없어요.")
            verify_memory_tree(source, root / "backups")
            previous = snapshot(root)
    memory = root / "mem0"
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        if (source / "mem0").exists():
            shutil.copytree(source / "mem0", stage / "new")
        if memory.exists():
            memory.rename(stage / "old")
        try:
            if (stage / "new").exists():
                (stage / "new").rename(memory)
            copy_db(source / "sia.sqlite3", path)
        except Exception:
            if memory.exists():
                memory.rename(stage / "failed")
            if (stage / "old").exists():
                (stage / "old").rename(memory)
            raise
    return "복원 완료 · 이전 데이터도 보관했어요. " + previous.name
