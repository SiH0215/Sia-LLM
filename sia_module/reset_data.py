"""Clear Sia's conversation database and local Mem0 data."""

import os
from pathlib import Path
import shutil
import stat

from .history import open_history


def verify_local_path(path):
    metadata = path.lstat()
    if path.is_symlink() or getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(f"데이터 경로의 링크를 확인해 주세요. {path}")


def verify_memory_tree(path, root):
    if path.parent != root or path.resolve() != path or not path.is_dir():
        raise OSError(f"장기기억 저장 경로를 확인해 주세요. {path}")
    verify_local_path(path)

    def fail(error):
        raise error

    for parent, folders, files in os.walk(path, onerror=fail, followlinks=False):
        for name in (*folders, *files):
            verify_local_path(Path(parent) / name)


def reset_data(storage):
    root = storage.absolute()
    if not os.path.lexists(root):
        return
    if root.resolve() != root or not root.is_dir():
        raise OSError(f"기록 저장 경로를 확인해 주세요. {root}")
    verify_local_path(root)

    database = root / "sia.sqlite3"
    memory = root / "mem0"
    staged = root / "mem0-reset-pending"
    if not any(os.path.lexists(path) for path in (database, memory, staged)):
        return
    if os.path.lexists(database):
        verify_local_path(database)

    with open_history(database) as history:
        connection = history.connection
        connection.execute("PRAGMA secure_delete = ON")
        moved = False
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute("SELECT 1 FROM sessions WHERE ended_at IS NULL LIMIT 1").fetchone():
                    raise RuntimeError("실행 중인 시아 세션이 있어요. 다른 시아 앱이나 CLI를 종료한 뒤 다시 시도해 주세요.")
                for target in (memory, staged):
                    if os.path.lexists(target):
                        verify_memory_tree(target, root)
                if staged.exists():
                    shutil.rmtree(staged)
                if memory.exists():
                    memory.rename(staged)
                    moved = True
                connection.execute("DELETE FROM messages")
                connection.execute("DELETE FROM self_events")
                connection.execute("DELETE FROM relation_base")
                connection.execute("DELETE FROM mood_state")
                connection.execute("DELETE FROM sessions")
        except BaseException:
            if moved:
                staged.rename(memory)
            raise

    if moved:
        verify_memory_tree(staged, root)
        shutil.rmtree(staged)
