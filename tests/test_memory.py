"""The memory store: records that last between runs, a log of every change (#40, #44), and
the runs the memory writer has learned from (#43).

The store is tested through its public interface, as the mail providers are; the
`memory` commands through the CLI, with the run config naming the store.
"""

import dataclasses
import re
import sqlite3
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from email_agent.cli import app
from email_agent.config import load_config
from email_agent.memory import (
    MemoryRecord,
    MemoryStore,
    NotAMemoryStoreError,
    RecordChangedError,
    RecordNotFoundError,
)

EXAMPLE = Path(__file__).parent.parent / 'examples' / 'config.toml'
RULE = 'Archive newsletters from Acme once they are read.'
EDITED = 'Archive newsletters from Acme, unless they mention invoices.'
RUN_ID = '20251215T093000Z-1a2b3c4d'


def add_rule(store: MemoryStore, text: str = RULE) -> MemoryRecord:
    return store.add(
        type='rule',
        text=text,
        source='user_direct',
        origin='public',
        why='Stated by the user.',
        by='memory add',
    )


def utc(stamp: str) -> datetime:
    time = datetime.fromisoformat(stamp)
    assert time.utcoffset() == timedelta(0), f'not a UTC time: {stamp}'
    return time


def not_sqlite(path: Path) -> Path:
    path.write_text('Just some notes, not a database.\n')
    return path


def another_database(path: Path) -> Path:
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE notes (text TEXT)')
    db.commit()
    db.close()
    return path


# --- the store ---


def test_a_missing_file_is_an_empty_memory_and_reading_it_creates_nothing(tmp_path):
    path = tmp_path / 'memory' / 'memory.db'
    store = MemoryStore(path)

    assert store.records() == []
    assert store.changes() == []
    assert not path.parent.exists()


def test_the_first_write_creates_the_file_and_its_folder(tmp_path):
    path = tmp_path / 'memory' / 'memory.db'
    before = datetime.now(UTC)

    record = add_rule(MemoryStore(path))

    after = datetime.now(UTC)
    assert path.is_file()
    assert (record.type, record.text, record.source, record.origin) == (
        'rule',
        RULE,
        'user_direct',
        'public',
    )
    assert record.usage_count == 0
    assert record.created_at == record.updated_at
    assert before <= utc(record.created_at) <= after


def test_records_last_between_stores_in_the_order_they_were_added(tmp_path):
    path = tmp_path / 'memory.db'
    rule = add_rule(MemoryStore(path))
    fact = MemoryStore(path).add(
        type='fact',
        text='Priya leads the Atlas project.',
        source='email_derived',
        origin='synthetic',
        why='Read in a message from Priya.',
        by=RUN_ID,
    )

    assert MemoryStore(path).records() == [rule, fact]
    assert rule.id != fact.id
    assert (fact.type, fact.source, fact.origin) == ('fact', 'email_derived', 'synthetic')
    assert [change.by for change in MemoryStore(path).changes()] == ['memory add', RUN_ID]


def test_an_empty_file_is_an_empty_memory_that_the_next_write_sets_up(tmp_path):
    # SQLite makes the file before the schema, so a first write that fails leaves 0 bytes.
    path = tmp_path / 'memory.db'
    path.touch()

    assert MemoryStore(path).records() == []
    record = add_rule(MemoryStore(path))
    assert MemoryStore(path).records() == [record]


def test_every_change_is_logged_with_when_what_why_and_by_whom(tmp_path):
    path = tmp_path / 'memory.db'

    record = add_rule(MemoryStore(path))

    [change] = MemoryStore(path).changes()
    assert change.at == record.created_at
    assert (change.record_id, change.action) == (record.id, 'add')
    assert (change.before, change.after) == (None, record)
    assert (change.why, change.by) == ('Stated by the user.', 'memory add')


def test_changes_are_listed_in_the_order_they_happened(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    first, second = add_rule(store), add_rule(store, 'Star mail from my manager.')

    assert [change.after for change in store.changes()] == [first, second]


@pytest.mark.parametrize('text', ['', '   \n'])
def test_a_record_needs_text(text, tmp_path):
    path = tmp_path / 'memory.db'

    with pytest.raises(ValueError):
        add_rule(MemoryStore(path), text)
    assert not path.exists()


@pytest.mark.parametrize('use', ['read', 'write', 'update', 'delete', 'check', 'mark'])
@pytest.mark.parametrize('make', [not_sqlite, another_database])
def test_a_file_that_isnt_a_memory_store_is_refused_and_left_alone(make, use, tmp_path):
    path = make(tmp_path / 'memory.db')
    before = path.read_bytes()

    with pytest.raises(NotAMemoryStoreError) as raised:
        store = MemoryStore(path)
        if use == 'read':
            store.records()
        elif use == 'write':
            add_rule(store)
        elif use == 'update':
            store.update(1, text=EDITED, why='Corrected.', by='memory edit')
        elif use == 'delete':
            store.delete(1, why='Revoked.', by='memory delete')
        elif use == 'check':
            store.has_learned_from(RUN_ID)
        else:
            store.mark_learned(RUN_ID)

    assert str(path) in str(raised.value)
    assert path.read_bytes() == before


# --- changing and removing records (#44) ---


def test_an_update_replaces_the_text_and_keeps_everything_else(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    record = add_rule(store)
    [record] = store.search('Acme', limit=5)  # used once, so its count is 1

    change = store.update(record.id, text=EDITED, why='Corrected by the user.', by='memory edit')

    [updated] = store.records()
    assert updated == dataclasses.replace(record, text=EDITED, updated_at=updated.updated_at)
    assert utc(updated.updated_at) >= utc(record.updated_at)
    assert (change.before, change.after) == (record, updated)


def test_an_update_can_give_the_record_a_new_origin(tmp_path):
    # The memory writer's new text is as sensitive as what it was written from (#43).
    store = MemoryStore(tmp_path / 'memory.db')
    record = add_rule(store)  # public

    change = store.update(
        record.id, text=EDITED, origin='email_content', why='Learned.', by='memory writer'
    )

    [updated] = store.records()
    assert (updated.text, updated.origin) == (EDITED, 'email_content')
    assert change.before is not None and change.before.origin == 'public'
    assert change.after == updated
    assert store.changes()[-1] == change


def test_a_delete_removes_the_record_and_leaves_the_rest(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    record, other = add_rule(store), add_rule(store, 'Star mail from my manager.')

    change = store.delete(record.id, why='Revoked by the user.', by='memory delete')

    assert store.records() == [other]
    assert (change.before, change.after) == (record, None)


def test_a_deleted_records_id_is_never_used_again(tmp_path):
    # The change log names records by ID, so an ID must keep meaning one record.
    store = MemoryStore(tmp_path / 'memory.db')
    gone = add_rule(store, 'Star mail from my manager.')
    store.delete(gone.id, why='Revoked.', by='memory delete')

    assert add_rule(store).id > gone.id


def test_updates_and_deletes_are_logged_with_the_record_before_and_after(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    added = add_rule(store)

    updated = store.update(added.id, text=EDITED, why='Corrected by the user.', by='memory edit')
    deleted = store.delete(added.id, why='Revoked by the user.', by=RUN_ID)

    assert store.changes()[1:] == [updated, deleted]
    assert (updated.record_id, updated.action) == (added.id, 'update')
    assert (updated.why, updated.by) == ('Corrected by the user.', 'memory edit')
    assert updated.after is not None and updated.at == updated.after.updated_at
    assert (deleted.record_id, deleted.action) == (added.id, 'delete')
    assert (deleted.before, deleted.after) == (updated.after, None)
    assert (deleted.why, deleted.by) == ('Revoked by the user.', RUN_ID)
    assert utc(updated.at) <= utc(deleted.at)


@pytest.mark.parametrize('made', [True, False], ids=['made', 'not-made-yet'])
@pytest.mark.parametrize('use', ['update', 'delete'])
def test_an_unknown_id_is_refused_and_changes_nothing(use, made, tmp_path):
    path = tmp_path / 'memory.db'
    store = MemoryStore(path)
    if made:
        add_rule(store)
    before = (store.records(), store.changes())

    with pytest.raises(RecordNotFoundError) as raised:
        if use == 'update':
            store.update(99, text=EDITED, why='Corrected.', by='memory edit')
        else:
            store.delete(99, why='Revoked.', by='memory delete')

    assert '99' in str(raised.value)
    assert (store.records(), store.changes()) == before
    assert path.exists() == made


@pytest.mark.parametrize('text', ['', '   \n'])
def test_an_update_needs_text(text, tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    record = add_rule(store)

    with pytest.raises(ValueError):
        store.update(record.id, text=text, why='Corrected.', by='memory edit')

    assert store.records() == [record]
    assert len(store.changes()) == 1


def test_a_record_deleted_while_a_search_runs_is_left_out_of_its_results(tmp_path, monkeypatch):
    # Another process (`memory delete` during a triage run) deletes a record the search
    # has ranked, before the search counts it. Every store call opens its own
    # connection, so the delete is slipped in there, as the search ends its ranking read.
    path = tmp_path / 'memory.db'
    gone = add_rule(MemoryStore(path))
    kept = add_rule(MemoryStore(path), 'Archive newsletters from Acme, unless urgent.')
    connect = sqlite3.connect
    deleted: list[int] = []

    class DeletedAfterRanking(sqlite3.Connection):
        def commit(self) -> None:
            super().commit()
            if not deleted:
                deleted.append(gone.id)
                MemoryStore(path).delete(gone.id, why='Revoked.', by='memory delete')

    monkeypatch.setattr(
        sqlite3,
        'connect',
        lambda *args, **kwargs: connect(*args, **kwargs, factory=DeletedAfterRanking),
    )

    found = MemoryStore(path).search('Acme newsletters', limit=5)

    assert deleted, 'no delete was slipped in: the search no longer commits after ranking'
    assert [(r.id, r.usage_count) for r in found] == [(kept.id, 1)]


# --- the memory writer and you, at the same time (#55) ---


def change(store: MemoryStore, use: str, shown: MemoryRecord):
    """The memory writer's update or delete of `shown`, the record as its model saw it."""
    if use == 'update':
        return store.update(shown.id, text=EDITED, why='Refined.', by='writer', expected=shown)
    return store.delete(shown.id, why='Withdrawn.', by='writer', expected=shown)


@pytest.mark.parametrize('use', ['update', 'delete'])
def test_a_change_to_a_record_as_it_was_read_goes_ahead_though_a_search_counted_it(use, tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    shown = add_rule(store)
    store.search('Acme newsletters', limit=5)  # a use isn't a change to what it says

    made = change(store, use, shown)

    assert made.before == dataclasses.replace(shown, usage_count=1)
    assert len(store.changes()) == 2


@pytest.mark.parametrize(
    'edit',
    [{'text': 'Keep newsletters from Acme.'}, {'text': RULE, 'origin': 'email_content'}],
    ids=['new-text', 'new-origin-only'],  # an origin changes where requests may go
)
@pytest.mark.parametrize('use', ['update', 'delete'])
def test_a_change_to_a_record_edited_since_it_was_read_is_refused_and_changes_nothing(
    use, edit, tmp_path
):
    # `memory edit` while the memory writer waited on its model: your edit is newer.
    store = MemoryStore(tmp_path / 'memory.db')
    shown = add_rule(store)
    store.update(shown.id, **edit, why='Changed.', by='memory edit')
    before = (store.records(), store.changes())

    with pytest.raises(RecordChangedError) as raised:
        change(store, use, shown)

    assert str(shown.id) in str(raised.value)
    assert (store.records(), store.changes()) == before


def test_the_learning_lock_lets_one_writer_in_at_a_time(tmp_path):
    path = tmp_path / 'memory' / 'memory.db'
    order: list[str] = []

    def second() -> None:
        with MemoryStore(path).learning_lock():
            order.append('second')

    with MemoryStore(path).learning_lock():
        waiting = threading.Thread(target=second, daemon=True)
        waiting.start()
        waiting.join(0.3)  # time enough to get in, if the lock let it
        order.append('first')
    waiting.join(5)

    assert order == ['first', 'second']
    assert not path.exists()  # the lock is beside the store: taking it makes none


def test_the_learning_lock_is_released_when_its_holder_raises(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    with pytest.raises(RuntimeError), store.learning_lock():
        raise RuntimeError('the model call failed')
    got_in = threading.Event()

    def again() -> None:
        with store.learning_lock():
            got_in.set()

    threading.Thread(target=again, daemon=True).start()

    assert got_in.wait(5)


# Run in a process of its own, as a second command would be.
TAKES_THE_LOCK = """\
import sys
from pathlib import Path
from email_agent.memory import MemoryStore
print('asking', flush=True)
with MemoryStore(Path(sys.argv[1])).learning_lock():
    print('in', flush=True)
"""


def test_the_learning_lock_holds_off_another_process(tmp_path):
    # triage and memory learn are separate commands: a lock only threads see won't do.
    store = MemoryStore(tmp_path / 'memory.db')
    with store.learning_lock():
        other = subprocess.Popen(
            [sys.executable, '-c', TAKES_THE_LOCK, str(tmp_path / 'memory.db')],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert other.stdout is not None
        assert other.stdout.readline() == 'asking\n'
        with pytest.raises(subprocess.TimeoutExpired):
            other.wait(timeout=0.5)  # time enough to get in, if nothing held it back
    out, _ = other.communicate(timeout=10)

    assert (other.returncode, out) == (0, 'in\n')


def test_the_example_config_keeps_memory_in_a_git_ignored_folder():
    # Memory can hold what your mail says, so it must never be committed: nor can
    # anything SQLite writes beside it.
    repo = EXAMPLE.parent.parent.resolve()
    folder = load_config(EXAMPLE).memory.path.parent.relative_to(repo)

    result = subprocess.run(['git', 'check-ignore', '-q', str(folder / 'any-file')], cwd=repo)

    assert result.returncode == 0, f'{folder}/ is not git-ignored'


# --- the runs the memory writer has learned from (#43) ---

OTHER_RUN = '20251215T101500Z-5e6f7a8b'


def test_no_run_is_learned_from_until_it_is_marked_and_checking_creates_nothing(tmp_path):
    store = MemoryStore(tmp_path / 'memory' / 'memory.db')

    assert not store.has_learned_from(RUN_ID)
    assert not (tmp_path / 'memory').exists()


def test_marking_a_run_learned_from_makes_the_store_and_marks_only_that_run(tmp_path):
    store = MemoryStore(tmp_path / 'memory' / 'memory.db')

    store.mark_learned(RUN_ID)

    assert store.has_learned_from(RUN_ID)
    assert not store.has_learned_from(OTHER_RUN)
    assert store.records() == [] and store.changes() == []


def test_marking_a_run_twice_is_harmless(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')

    store.mark_learned(RUN_ID)
    store.mark_learned(RUN_ID)

    assert store.has_learned_from(RUN_ID)


def test_marking_a_run_leaves_the_records_and_the_change_log_alone(tmp_path):
    store = MemoryStore(tmp_path / 'memory.db')
    record = add_rule(store)
    changes = store.changes()

    store.mark_learned(RUN_ID)

    assert store.records() == [record]
    assert store.changes() == changes


def made_before_runs_were_marked(path: Path) -> None:
    """Leave only the tables a store had before #43: records and changes."""
    db = sqlite3.connect(path)
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        if name not in ('records', 'changes') and not name.startswith('sqlite_'):
            db.execute(f'DROP TABLE "{name}"')
    db.commit()
    db.close()


def test_a_store_made_before_runs_were_marked_has_learned_from_none_and_can_mark_one(tmp_path):
    path = tmp_path / 'memory.db'
    store = MemoryStore(path)
    record = add_rule(store)
    made_before_runs_were_marked(path)

    assert not store.has_learned_from(RUN_ID)
    store.mark_learned(RUN_ID)

    assert store.has_learned_from(RUN_ID)
    assert store.records() == [record]


# --- the memory commands ---


def memory(config_file: Path, *args: str):
    return CliRunner().invoke(app, ['memory', *args, '--config', str(config_file)])


def store_of(config_file: Path) -> MemoryStore:
    return MemoryStore(load_config(config_file).memory.path)


COMMANDS = [('list',), ('add', RULE), ('edit', '1', EDITED), ('delete', '1'), ('log',)]


def test_memory_add_stores_your_rule_and_prints_its_id(config_file):
    result = memory(config_file, 'add', RULE)

    assert result.exit_code == 0, result.output
    printed = re.fullmatch(r'Added rule (\d+)\.\n', result.stdout)
    assert printed, result.stdout
    [record] = store_of(config_file).records()
    assert record.id == int(printed[1])
    assert (record.type, record.text, record.source) == ('rule', RULE, 'user_direct')
    assert record.origin == 'public'  # typed by the user, from no mailbox: never restricts routing
    [change] = store_of(config_file).changes()
    assert change.by == 'memory add'
    assert change.why


def test_memory_list_shows_each_records_id_type_source_and_text(config_file):
    memory(config_file, 'add', RULE)
    store_of(config_file).add(
        type='fact',
        text='Priya leads the Atlas project.',
        source='email_derived',
        origin='synthetic',
        why='Read in a message from Priya.',
        by=RUN_ID,
    )
    rule, fact = store_of(config_file).records()

    result = memory(config_file, 'list')

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        f'{rule.id}  rule  user_direct  {RULE}',
        f'{fact.id}  fact  email_derived  Priya leads the Atlas project.',
    ]


def test_an_empty_memory_lists_nothing_and_creates_no_file(config_file):
    result = memory(config_file, 'list')

    assert result.exit_code == 0, result.output
    assert result.stdout == 'No records.\n'
    assert not load_config(config_file).memory.path.exists()


@pytest.mark.parametrize('text', ['', '   '])
def test_a_blank_rule_is_refused(text, config_file):
    result = memory(config_file, 'add', text)

    assert result.exit_code == 2  # a usage error
    assert store_of(config_file).records() == []


@pytest.mark.parametrize('args', COMMANDS)
def test_a_file_that_isnt_a_memory_store_is_a_short_error(args, config_file):
    path = load_config(config_file).memory.path
    path.parent.mkdir(parents=True)
    not_sqlite(path)

    result = memory(config_file, *args)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert str(path) in result.stderr
    assert path.read_text() == 'Just some notes, not a database.\n'


@pytest.mark.parametrize('args', COMMANDS)
def test_the_memory_commands_find_the_store_through_the_config(args, tmp_path):
    missing = tmp_path / 'nowhere.toml'

    without = CliRunner().invoke(app, ['memory', *args])
    bad = CliRunner().invoke(app, ['memory', *args, '--config', str(missing)])

    assert without.exit_code == 2  # a usage error: --config is required
    assert bad.exit_code == 1
    assert isinstance(bad.exception, SystemExit)  # reported, not a crash
    assert str(missing) in bad.stderr


def test_memory_edit_replaces_a_records_text_and_prints_what_changed(config_file):
    memory(config_file, 'add', RULE)

    result = memory(config_file, 'edit', '1', f'  {EDITED}\n')

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        'Edited rule 1.',
        f'    before: {RULE}',
        f'    after: {EDITED}',
    ]
    [record] = store_of(config_file).records()
    assert (record.id, record.text) == (1, EDITED)
    change = store_of(config_file).changes()[-1]
    assert (change.action, change.by) == ('update', 'memory edit')
    assert change.why


def test_memory_delete_removes_a_record_and_prints_it(config_file):
    memory(config_file, 'add', RULE)
    memory(config_file, 'add', 'Star mail from my manager.')

    result = memory(config_file, 'delete', '1')

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ['Deleted rule 1.', f'    before: {RULE}']
    assert [r.id for r in store_of(config_file).records()] == [2]
    change = store_of(config_file).changes()[-1]
    assert (change.action, change.by) == ('delete', 'memory delete')
    assert change.why


@pytest.mark.parametrize('made', [True, False], ids=['made', 'not-made-yet'])
@pytest.mark.parametrize('args', [('edit', '99', EDITED), ('delete', '99')])
def test_an_unknown_id_is_a_short_error_and_changes_nothing(args, made, config_file):
    if made:
        memory(config_file, 'add', RULE)
    before = (store_of(config_file).records(), store_of(config_file).changes())

    result = memory(config_file, *args)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert result.stderr == 'No record 99.\n'
    assert (store_of(config_file).records(), store_of(config_file).changes()) == before
    assert load_config(config_file).memory.path.exists() == made


@pytest.mark.parametrize('text', ['', '   '])
def test_a_blank_edit_is_refused(text, config_file):
    memory(config_file, 'add', RULE)

    result = memory(config_file, 'edit', '1', text)

    assert result.exit_code == 2  # a usage error
    assert [r.text for r in store_of(config_file).records()] == [RULE]


def test_memory_log_shows_every_change_newest_first(config_file):
    memory(config_file, 'add', RULE)
    memory(config_file, 'edit', '1', EDITED)
    store_of(config_file).add(
        type='fact',
        text='Priya leads the Atlas project.',
        source='email_derived',
        origin='synthetic',
        why='Read in a message from Priya.',
        by=RUN_ID,
    )
    memory(config_file, 'delete', '1')
    added, edited, fact, deleted = store_of(config_file).changes()

    result = memory(config_file, 'log')

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        f'{deleted.at}  delete rule 1  by memory delete',
        f'    why: {deleted.why}',
        f'    before: {EDITED}',
        f'{fact.at}  add fact 2  by {RUN_ID}',
        '    why: Read in a message from Priya.',
        '    after: Priya leads the Atlas project.',
        f'{edited.at}  update rule 1  by memory edit',
        f'    why: {edited.why}',
        f'    before: {RULE}',
        f'    after: {EDITED}',
        f'{added.at}  add rule 1  by memory add',
        f'    why: {added.why}',
        f'    after: {RULE}',
    ]


def test_an_empty_log_says_so_and_creates_no_file(config_file):
    result = memory(config_file, 'log')

    assert result.exit_code == 0, result.output
    assert result.stdout == 'No changes.\n'
    assert not load_config(config_file).memory.path.exists()
