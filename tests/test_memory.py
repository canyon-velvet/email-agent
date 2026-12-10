"""The memory store: records that last between runs, and a log of every change (#40).

The store is tested through its public interface, as the mail providers are; the
`memory` commands through the CLI, with the run config naming the store.
"""

import re
import sqlite3
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from email_agent.cli import app
from email_agent.config import load_config
from email_agent.memory import MemoryRecord, MemoryStore, NotAMemoryStoreError

EXAMPLE = Path(__file__).parent.parent / 'examples' / 'config.toml'
RULE = 'Archive newsletters from Acme once they are read.'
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


@pytest.mark.parametrize('use', ['read', 'write'])
@pytest.mark.parametrize('make', [not_sqlite, another_database])
def test_a_file_that_isnt_a_memory_store_is_refused_and_left_alone(make, use, tmp_path):
    path = make(tmp_path / 'memory.db')
    before = path.read_bytes()

    with pytest.raises(NotAMemoryStoreError) as raised:
        store = MemoryStore(path)
        if use == 'read':
            store.records()
        else:
            add_rule(store)

    assert str(path) in str(raised.value)
    assert path.read_bytes() == before


def test_the_example_config_keeps_memory_in_a_git_ignored_folder():
    # Memory can hold what your mail says, so it must never be committed: nor can
    # anything SQLite writes beside it.
    repo = EXAMPLE.parent.parent.resolve()
    folder = load_config(EXAMPLE).memory.path.parent.relative_to(repo)

    result = subprocess.run(['git', 'check-ignore', '-q', str(folder / 'any-file')], cwd=repo)

    assert result.returncode == 0, f'{folder}/ is not git-ignored'


# --- the memory commands ---


def memory(config_file: Path, *args: str):
    return CliRunner().invoke(app, ['memory', *args, '--config', str(config_file)])


def store_of(config_file: Path) -> MemoryStore:
    return MemoryStore(load_config(config_file).memory.path)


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


@pytest.mark.parametrize('args', [('list',), ('add', RULE)])
def test_a_file_that_isnt_a_memory_store_is_a_short_error(args, config_file):
    path = load_config(config_file).memory.path
    path.parent.mkdir(parents=True)
    not_sqlite(path)

    result = memory(config_file, *args)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert str(path) in result.stderr
    assert path.read_text() == 'Just some notes, not a database.\n'


@pytest.mark.parametrize('args', [('list',), ('add', RULE)])
def test_the_memory_commands_find_the_store_through_the_config(args, tmp_path):
    missing = tmp_path / 'nowhere.toml'

    without = CliRunner().invoke(app, ['memory', *args])
    bad = CliRunner().invoke(app, ['memory', *args, '--config', str(missing)])

    assert without.exit_code == 2  # a usage error: --config is required
    assert bad.exit_code == 1
    assert isinstance(bad.exception, SystemExit)  # reported, not a crash
    assert str(missing) in bad.stderr
