"""Short-lived read-only connections shared by desktop views and backups."""

import sqlite3
from contextlib import closing


def read_only(path, *, timeout=0.25):
    uri = path.resolve().as_uri() + "?mode=ro"
    return closing(sqlite3.connect(uri, uri=True, timeout=timeout))


def saved_state(path, read, fallback):
    if path.is_file():
        try:
            with read_only(path, timeout=0.2) as db:
                return read(db)
        except sqlite3.OperationalError:
            pass
    return fallback()
