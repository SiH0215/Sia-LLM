"""Isolated copy of the current progress for one test run."""

import os
import shutil
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import gettempdir
from uuid import uuid4

from .database import read_only
from .reset_data import verify_local_path, verify_memory_tree
from .settings_data import copy_db


PREFIX = "el-sia-test-"


def _lock(handle):
    # The OS releases this lock even when the process is killed.
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _marker(root):
    return f"El Sia test storage v1 {root.name}".encode()


def _remove(root):
    if os.path.lexists(root):
        verify_memory_tree(root, root.parent)
        shutil.rmtree(root)


def cleanup_stale_tests():
    try:
        leases = list(Path(gettempdir()).resolve().glob(PREFIX + "*.lease"))
    except OSError:
        return
    for lease in leases:
        token = lease.stem[len(PREFIX):]
        if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
            continue
        root = lease.with_suffix("")
        try:
            verify_local_path(lease)
            with lease.open("r+b") as handle:
                _lock(handle)
                if handle.read(128) != _marker(root):
                    continue
                _remove(root)
            lease.unlink()
        except OSError:
            # Active or temporarily inaccessible. Retry on the next launch.
            continue


@contextmanager
def _test_directory():
    root = Path(gettempdir()).resolve() / (PREFIX + uuid4().hex)
    lease = root.with_suffix(".lease")
    owner = lease.open("x+b")
    try:
        with owner as handle:
            _lock(handle)
            root.mkdir(mode=0o700)
            handle.write(_marker(root))
            handle.flush()
            try:
                yield root
            finally:
                _remove(root)
    finally:
        if not os.path.lexists(root):
            lease.unlink(missing_ok=True)


def copy_memory_file(source, destination):
    if Path(source).suffix in (".sqlite", ".sqlite3", ".db"):
        with read_only(Path(source), timeout=5) as src, closing(sqlite3.connect(destination)) as dst:
            src.backup(dst)
    else:
        shutil.copyfile(source, destination)


@contextmanager
def test_storage(original, use_memory):
    previous_dir = os.environ.get("MEM0_DIR")
    with _test_directory() as root:
        database = original / "sia.sqlite3"
        if database.exists():
            copy_db(database, root / database.name)
        memory = original / "mem0"
        if use_memory and memory.exists():
            verify_memory_tree(memory, original)
            shutil.copytree(memory, root / "mem0", copy_function=copy_memory_file,
                            ignore=shutil.ignore_patterns(".lock", "*-wal", "*-shm", "*-journal"))
        try:
            yield root
        finally:
            if previous_dir is None:
                os.environ.pop("MEM0_DIR", None)
            else:
                os.environ["MEM0_DIR"] = previous_dir
