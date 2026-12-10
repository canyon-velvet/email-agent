import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from email_agent.mail.mail_provider import DataOrigin

RecordType = Literal['rule', 'fact']
Source = Literal['user_direct', 'email_derived']

APPLICATION_ID = 0x454D4147

SCHEMA = f"""
BEGIN;
PRAGMA application_id = {APPLICATION_ID};
CREATE TABLE records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,  -- AUTOINCREMENT: a deleted record's ID is never reused
    type TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    origin TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    usage_count INTEGER NOT NULL
);
CREATE TABLE changes (
    id INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    record_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    before TEXT,  -- the record as JSON, or NULL
    after TEXT,
    why TEXT NOT NULL,
    by TEXT NOT NULL
);
COMMIT;
"""

class NotAMemoryStoreError(Exception): ...

@dataclass(frozen=True)
class MemoryRecord:
    id: int
    type: RecordType
    text: str
    source: Source
    origin: DataOrigin
    created_at: str
    updated_at: str
    usage_count: int

@dataclass(frozen=True)
class MemoryChange:
    at: str
    record_id: int
    action: Literal['add']
    before: MemoryRecord | None
    after: MemoryRecord | None
    why: str
    by: str

class MemoryStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    def add(self,
            *,
            type: RecordType,
            text: str,
            source: Source,
            origin: DataOrigin,
            why: str,
            by: str
    ) -> MemoryRecord:
        if not text.strip():
            raise ValueError('a memory record needs text')
        is_new = not self._path.exists()
        if is_new:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db:
            if is_new:
                db.executescript(SCHEMA)
            self._check(db)
            now = datetime.now(UTC).isoformat()
            with db:  # one transaction: the record and its change are saved together, or neither
                cursor = db.execute(
                    'INSERT INTO records'
                    ' (type, text, source, origin, created_at, updated_at, usage_count)'
                    ' VALUES (?, ?, ?, ?, ?, ?, 0)',
                    (type, text, source, origin, now, now),
                )
                assert cursor.lastrowid is not None  # set by every INSERT
                record = MemoryRecord(cursor.lastrowid, type, text, source, origin, now, now, 0)
                db.execute(
                    'INSERT INTO changes (at, record_id, action, before, after, why, by)'
                    ' VALUES (?, ?, ?, NULL, ?, ?, ?)',
                    (now, record.id, 'add', json.dumps(asdict(record)), why, by),
                )
        return record

    def records(self) -> list[MemoryRecord]:
        rows = self._read(
            'SELECT id, type, text, source, origin, created_at, updated_at, usage_count'
            ' FROM records ORDER BY id'
        )
        return [MemoryRecord(*row) for row in rows]

    
    def changes(self) -> list[MemoryChange]:
        rows = self._read(
            'SELECT at, record_id, action, before, after, why, by FROM changes ORDER BY id'
        )
        return [
            MemoryChange(at, record_id, action, _from_json(before), _from_json(after), why, by)
            for at, record_id, action, before, after, why, by in rows
        ]

    def _read(self, sql: str) -> list[Any]:
        if not self._path.exists():
            return []
        with closing(sqlite3.connect(self._path)) as db:
            self._check(db)
            return db.execute(sql).fetchall()


    def _check(self, db: sqlite3.Connection) -> None:
        try:
            (application_id,) = db.execute('PRAGMA application_id').fetchone()
        except sqlite3.DatabaseError:
            application_id = None
        if application_id != APPLICATION_ID:
            raise NotAMemoryStoreError(f'{self._path} is not a memory store')

def _from_json(text: str | None) -> MemoryRecord | None:
    return None if text is None else MemoryRecord(**json.loads(text))
