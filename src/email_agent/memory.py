"""The memory store: what the agent remembers between runs, and how it came to.

One SQLite file holds three tables. `records` is the current state: one row per rule or
fact. `changes` is an append-only log with one row per change: when, the record before
and after, why, and by whom. A record and its change are written in one transaction, so
neither is ever saved without the other. `learned_runs` lists the runs the memory writer
has finished learning from, so it never learns from one twice. One local file suits a
single-user, local-first tool: no server, and the file stays on this machine.

The memory writer reads, waits seconds for a model, then writes, so it needs more than
SQLite's transactions. One writer at a time holds the learning lock, and its updates
and deletes name the record as its model saw it, so they never overwrite your edit.
"""

import fcntl
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from email_agent.mail.mail_provider import DataOrigin

RecordType = Literal['rule', 'fact']
Source = Literal['user_direct', 'email_derived']

# A record's columns, in MemoryRecord's field order, so MemoryRecord(*row) builds one.
COLUMNS = 'id, type, text, source, origin, created_at, updated_at, usage_count'

# Not in SCHEMA, which runs only when a file is made: stores made before this table get
# it from their first mark_learned, and until then have learned from no run.
LEARNED_RUNS = 'CREATE TABLE IF NOT EXISTS learned_runs (run_id TEXT PRIMARY KEY, at TEXT NOT NULL)'

# Written into the file's header when the store is made, so a file can be recognised as one.
APPLICATION_ID = 0x454D4147  # any 32-bit number; these bytes spell 'EMAG'

# Run once, when the file is made. BEGIN...COMMIT makes it all or nothing.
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


class NotAMemoryStoreError(Exception):
    """The file is not a memory store: not SQLite, or a SQLite file this store didn't make.

    The message names the file. The file is left as it was.
    """


class RecordNotFoundError(Exception):
    """No record has this ID: none was made with it, or it was deleted."""


class RecordChangedError(Exception):
    """The record has changed since it was read, so a change based on that read is refused."""


@dataclass(frozen=True)
class MemoryRecord:
    """One rule or fact, as it is now.

    `source` says who it came from: `user_direct` (the user said it) or `email_derived`
    (the agent read it in mail). `origin` is the data origin of what it was learned from,
    so the router treats the record like that data. Times are ISO 8601, in UTC.
    """

    id: int
    type: RecordType
    text: str
    source: Source
    origin: DataOrigin
    created_at: str
    updated_at: str
    usage_count: int  # how many times a search has returned it


@dataclass(frozen=True)
class MemoryChange:
    """One entry in the change log: a record before and after one change.

    `before` is None for an add, and `after` for a delete. `by` is who made the change:
    a command, such as 'memory add', or a run ID.
    """

    at: str
    record_id: int
    action: Literal['add', 'update', 'delete']
    before: MemoryRecord | None
    after: MemoryRecord | None
    why: str
    by: str


class MemoryStore:
    """The memory in one SQLite file.

    A missing or empty file is an empty memory: reading it creates nothing, and the first
    write creates the file and its folder. Every call opens the file, checks it is a memory
    store, and closes it again, so no connection is left open between calls.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def add(
        self, *, type: RecordType, text: str, source: Source, origin: DataOrigin, why: str, by: str
    ) -> MemoryRecord:
        """Store a new record, log the change, and return the record.

        It starts with a usage count of 0. Raises ValueError if `text` is blank, and
        NotAMemoryStoreError if the file is something else; neither writes anything.
        """
        if not text.strip():
            raise ValueError('a memory record needs text')
        is_new = not self._is_made()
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
        """Every record, in the order they were added."""
        rows = self._read(f'SELECT {COLUMNS} FROM records ORDER BY id')
        return [MemoryRecord(*row) for row in rows]

    def update(
        self,
        record_id: int,
        *,
        text: str,
        why: str,
        by: str,
        origin: DataOrigin | None = None,
        expected: MemoryRecord | None = None,
    ) -> MemoryChange:
        """Replace a record's text, log the change, and return it.

        The record keeps its ID, type, source, creation time and usage count, and its
        origin unless `origin` gives a new one; its `updated_at` becomes the change's
        time. With `expected`, the record as it was read, raises RecordChangedError if
        it has changed since, apart from its usage count. Raises ValueError if `text` is
        blank, RecordNotFoundError if no record has the ID, and NotAMemoryStoreError if
        the file is something else; none of them writes anything.
        """
        if not text.strip():
            raise ValueError('a memory record needs text')
        if not self._is_made():
            raise RecordNotFoundError(f'No record {record_id}.')
        with closing(sqlite3.connect(self._path)) as db:
            self._check(db)
            with db:
                # Take the write lock before reading, so the record can't change between
                # the read and the write. Raising inside `with db` rolls it all back.
                db.execute('BEGIN IMMEDIATE')
                now = datetime.now(UTC).isoformat()
                row = db.execute(
                    f'SELECT {COLUMNS} FROM records WHERE id = ?', (record_id,)
                ).fetchone()
                if row is None:
                    raise RecordNotFoundError(f'No record {record_id}.')
                before = MemoryRecord(*row)
                _check_unchanged(before, expected)
                origin = before.origin if origin is None else origin
                after = replace(before, text=text, origin=origin, updated_at=now)
                db.execute(
                    'UPDATE records SET text = ?, origin = ?, updated_at = ? WHERE id = ?',
                    (text, origin, now, record_id),
                )
                db.execute(
                    'INSERT INTO changes (at, record_id, action, before, after, why, by)'
                    ' VALUES (?, ?, ?, ?, ?, ?, ?)',
                    (
                        now,
                        record_id,
                        'update',
                        json.dumps(asdict(before)),
                        json.dumps(asdict(after)),
                        why,
                        by,
                    ),
                )
        return MemoryChange(
            at=now, record_id=record_id, action='update', before=before, after=after, why=why, by=by
        )

    def delete(
        self, record_id: int, *, why: str, by: str, expected: MemoryRecord | None = None
    ) -> MemoryChange:
        """Remove a record, log the change, and return it. Its ID is never used again.

        With `expected`, the record as it was read, raises RecordChangedError if it has
        changed since, apart from its usage count. Raises RecordNotFoundError if no record
        has the ID, and NotAMemoryStoreError if the file is something else; none of them
        writes anything.
        """
        if not self._is_made():
            raise RecordNotFoundError(f'No record {record_id}.')
        with closing(sqlite3.connect(self._path)) as db:
            self._check(db)
            with db:
                # Take the write lock before reading, so the record can't change between
                # the read and the write. Raising inside `with db` rolls it all back.
                db.execute('BEGIN IMMEDIATE')
                now = datetime.now(UTC).isoformat()
                row = db.execute(
                    f'SELECT {COLUMNS} FROM records WHERE id = ?', (record_id,)
                ).fetchone()
                if row is None:
                    raise RecordNotFoundError(f'No record {record_id}.')
                before = MemoryRecord(*row)
                _check_unchanged(before, expected)
                after = None
                db.execute('DELETE FROM records WHERE id = ?', (record_id,))
                db.execute(
                    'INSERT INTO changes (at, record_id, action, before, after, why, by)'
                    ' VALUES (?, ?, ?, ?, NULL, ?, ?)',
                    (now, record_id, 'delete', json.dumps(asdict(before)), why, by),
                )
        return MemoryChange(
            at=now, record_id=record_id, action='delete', before=before, after=after, why=why, by=by
        )

    def changes(self) -> list[MemoryChange]:
        """The change log, in the order the changes happened."""
        rows = self._read(
            'SELECT at, record_id, action, before, after, why, by FROM changes ORDER BY id'
        )
        return [
            MemoryChange(at, record_id, action, _from_json(before), _from_json(after), why, by)
            for at, record_id, action, before, after, why, by in rows
        ]

    def search(self, query: str, limit: int, *, count: bool = True) -> list[MemoryRecord]:
        """The records that match any word of `query`, best match first, at most `limit`.

        Matching ignores case and word endings ("newsletter" finds "newsletters"), and
        ranks by BM25: records that match more of the words, and rarer ones, come first.
        Every word is searched as a plain word, so quotes and search operators in the
        query can't break it. Each record returned has its usage count raised, and comes
        back with the new count, read in the same transaction that counted it, so a
        record deleted meanwhile is left out; with `count` false, as for a search that
        isn't a use, no count is raised. Raising it is not a change to what memory says, so
        it isn't logged and leaves `updated_at` alone. A query with no words, or a store not
        made yet, gives no records; a file that isn't a store raises NotAMemoryStoreError.
        """
        words = re.findall(r'\w+', query)
        if not words:
            return []
        if not self._is_made():
            return []
        match = ' OR '.join(f'"{word}"' for word in words)
        with closing(sqlite3.connect(self._path)) as db:
            self._check(db)
            # A full-text index built for this search only: a temp table lives as long as
            # the connection, so there is no index on disk to migrate or keep in sync.
            db.execute(
                "CREATE VIRTUAL TABLE temp.found USING fts5(text, tokenize='porter unicode61');"
            )
            db.execute('INSERT INTO temp.found (rowid, text) SELECT id, text FROM records;')
            ids = [
                rowid
                for (rowid,) in db.execute(
                    'SELECT rowid FROM temp.found WHERE found MATCH ? ORDER BY rank LIMIT ?',
                    (match, limit),
                )
            ]
            # End the read the INSERT above began, so the UPDATE asks for the write lock
            # afresh and waits for another writer, rather than failing at once.
            db.commit()
            with db:
                if count:
                    db.executemany(
                        'UPDATE records SET usage_count = usage_count + 1 WHERE id = ?',
                        [(i,) for i in ids],
                    )
                rows = db.execute(f'SELECT {COLUMNS} FROM records').fetchall()
        by_id = {row[0]: MemoryRecord(*row) for row in rows}
        return [by_id[i] for i in ids if i in by_id]

    def mark_learned(self, run_id: str) -> None:
        """Record that the memory writer has finished learning from the run `run_id`.

        Marking a run again changes nothing. Raises NotAMemoryStoreError if the file is
        something else, and writes nothing then.
        """
        is_new = not self._is_made()
        if is_new:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db:
            if is_new:
                db.executescript(SCHEMA)
            self._check(db)
            now = datetime.now(UTC).isoformat()
            with db:
                db.execute(LEARNED_RUNS)
                db.execute(
                    'INSERT OR IGNORE INTO learned_runs (run_id, at) VALUES (?, ?)', (run_id, now)
                )

    @contextmanager
    def learning_lock(self) -> Iterator[None]:
        """Hold the store for one memory writer at a time: another that asks waits here.

        The lock is a file beside the store, its name with `.lock` added, made with the
        folder if need be; taking it makes no store. The system releases it when the
        holder closes the file, or exits, even by a crash, so memory is never left
        locked. Only writers take it: `memory edit` and the agent's searches don't wait.
        It isn't reentrant: a holder that asks for it again waits forever.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path.with_name(f'{self._path.name}.lock'), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # waits; closing the file releases it
            yield

    def has_learned_from(self, run_id: str) -> bool:
        """Whether the memory writer has finished learning from the run `run_id`.

        A store not made yet, or made before runs were marked, has learned from none;
        checking creates nothing. Raises NotAMemoryStoreError if the file is something else.
        """
        # Ask SQLite's catalog first: querying a missing table raises OperationalError,
        # which also means a locked or damaged file, so catching it would hide those.
        if not self._read(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'learned_runs'"
        ):
            return False

        row = self._read('SELECT run_id FROM learned_runs WHERE run_id = ?', (run_id,))
        return bool(row)

    def _read(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        """The rows `sql` selects, with `params` for its placeholders, or none if the store
        isn't made yet."""
        if not self._is_made():  # connect() would create the file
            return []
        with closing(sqlite3.connect(self._path)) as db:
            self._check(db)
            return db.execute(sql, params).fetchall()

    def _is_made(self) -> bool:
        """Whether the file exists and holds something.

        connect() creates the file before the schema is written, so a first write that
        failed leaves 0 bytes. SQLite reads that as an empty database, so it is no store.
        """
        return self._path.exists() and self._path.stat().st_size > 0

    def _check(self, db: sqlite3.Connection) -> None:
        """Raise NotAMemoryStoreError unless `db` is a file this store made."""
        try:
            (application_id,) = db.execute('PRAGMA application_id').fetchone()
        except sqlite3.DatabaseError as e:
            # Only 'file is not a database' means not ours. A locked, unreadable, or
            # damaged store raises as it is, so it's never called something else.
            if e.sqlite_errorcode != sqlite3.SQLITE_NOTADB:
                raise
            application_id = None
        if application_id != APPLICATION_ID:
            raise NotAMemoryStoreError(f'{self._path} is not a memory store')


def _check_unchanged(record: MemoryRecord, expected: MemoryRecord | None) -> None:
    """Raise RecordChangedError if `record`, as stored now, isn't `expected`, as read.

    A use isn't a change: the usage count is left out, since a search raises it.
    """
    if expected is not None and replace(record, usage_count=0) != replace(expected, usage_count=0):
        raise RecordChangedError(f'Record {record.id} has changed since it was read.')


def _from_json(text: str | None) -> MemoryRecord | None:
    """A record from the change log's JSON copy; None stays None."""
    return None if text is None else MemoryRecord(**json.loads(text))
