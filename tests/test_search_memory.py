"""search_memory: the agent checks memory for rules before acting on a message (#41).

The search itself is tested through the store; the tool through Seam 1, a triage run
with a scripted model, where what matters is what the model is sent next and where
that request goes.
"""

import json
import sqlite3
import threading
from pathlib import Path

import pytest

from email_agent.mail import FixtureProvider
from email_agent.mail.mail_provider import DataOrigin
from email_agent.memory import (
    MemoryRecord,
    MemoryStore,
    NotAMemoryStoreError,
    RecordType,
    Source,
)
from email_agent.model import (
    AssistantMessage,
    ModelReply,
    ScriptedModelClient,
    StopReason,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    Usage,
)
from email_agent.router import Destination, ModelRouter
from email_agent.trace import TraceEvent, read_trace, start_run
from email_agent.triage import run_triage
from email_agent.user import ScriptedUser

ACME = 'Archive newsletters from Acme once they are read.'
CEO = "Star mail from Acme's CEO."
INVOICES = 'Label invoices from Bob as Finance.'
# Unrelated records, so the words above are rare enough for BM25 to rank by.
OTHERS = (
    'Star mail from my manager.',
    'Keep travel bookings in the inbox until the trip is over.',
    'Mark build notifications as read.',
)
CONTRACT = Path(__file__).parent / 'fixtures' / 'mailboxes' / 'contract'
LUNCH = '19a8f3c2b1d04e01'  # an unread message in the contract mailbox


def remember(
    store: MemoryStore,
    text: str,
    *,
    type: RecordType = 'rule',
    source: Source = 'user_direct',
    origin: DataOrigin = 'public',
) -> MemoryRecord:
    return store.add(
        type=type,
        text=text,
        source=source,
        origin=origin,
        why='Set up by the test.',
        by='memory add',
    )


@pytest.fixture
def memory(tmp_path) -> MemoryStore:
    """A memory holding the Acme, CEO and invoices rules, then the unrelated ones."""
    store = MemoryStore(tmp_path / 'memory.db')
    for text in (ACME, CEO, INVOICES, *OTHERS):
        remember(store, text)
    return store


def texts(records: list[MemoryRecord]) -> list[str]:
    return [record.text for record in records]


# --- the search ---


def test_a_search_finds_records_by_their_words_best_match_first(memory):
    # Both mention Acme; only one is also about newsletters.
    assert texts(memory.search('Acme newsletters', limit=5)) == [ACME, CEO]


def test_a_search_ignores_case_and_word_endings(memory):
    assert texts(memory.search('NEWSLETTER', limit=5)) == [ACME]
    assert texts(memory.search('invoice', limit=5)) == [INVOICES]


def test_a_search_returns_at_most_its_limit(memory):
    found = memory.search('Acme newsletters', limit=1)

    assert texts(found) == [ACME]


def test_no_match_is_an_empty_result(memory):
    assert memory.search('dentist appointment', limit=5) == []


# Each holds the word Acme, among quotes, FTS5 operators and other punctuation.
AWKWARD_QUERIES = [
    '"Acme',
    'Acme"',
    "Acme's",
    'Acme AND',
    'OR Acme',
    'NOT Acme',
    '-Acme',
    '+Acme',
    'Acme*',
    '^Acme',
    'NEAR(Acme',
    '(Acme',
    'Acme)',
    '{Acme}',
    'text:Acme',
    'Acme; DROP TABLE records; --',
]


@pytest.mark.parametrize('query', AWKWARD_QUERIES)
def test_quotes_and_search_operators_in_a_query_are_just_words(query, memory):
    assert ACME in texts(memory.search(query, limit=10))
    assert len(memory.records()) == 3 + len(OTHERS)


@pytest.mark.parametrize('query', ['', '   ', '"', '*', '()', '-', '"" ^'])
def test_a_query_with_no_words_finds_nothing_rather_than_failing(query, memory):
    assert memory.search(query, limit=5) == []


def test_each_record_a_search_returns_has_its_usage_count_increased(memory):
    memory.search('Acme newsletters', limit=1)  # matches Acme and CEO; returns Acme
    found = memory.search('Acme newsletters', limit=5)

    counts = {record.text: record.usage_count for record in memory.records()}
    assert counts == {ACME: 2, CEO: 1, INVOICES: 0, **dict.fromkeys(OTHERS, 0)}
    assert [record.usage_count for record in found] == [2, 1]  # as they are now


def test_a_search_that_isnt_a_use_leaves_every_usage_count_alone(memory):
    # The memory writer's searches: it compares rules, the agent doesn't follow them (#55).
    memory.search('Acme newsletters', limit=1)
    found = memory.search('Acme newsletters', limit=5, count=False)

    counts = {record.text: record.usage_count for record in memory.records()}
    assert counts == {ACME: 1, CEO: 0, INVOICES: 0, **dict.fromkeys(OTHERS, 0)}
    assert [record.usage_count for record in found] == [1, 0]


def test_a_search_changes_nothing_else(memory):
    # Usage isn't a change to what memory says, so it's not in the change log.
    records, changes = memory.records(), memory.changes()

    memory.search('Acme newsletters', limit=5)

    assert memory.changes() == changes
    after = memory.records()
    assert [(r.text, r.updated_at) for r in after] == [(r.text, r.updated_at) for r in records]


def test_a_search_waits_for_another_writer_instead_of_failing(memory, tmp_path):
    # Another run's add(), say. SQLite waits up to 5 seconds for a lock, as add() does.
    writer = sqlite3.connect(tmp_path / 'memory.db', check_same_thread=False)
    writer.execute('BEGIN IMMEDIATE')  # holds the write lock
    release = threading.Timer(0.2, writer.commit)
    release.start()
    try:
        found = memory.search('Acme newsletters', limit=1)
    finally:
        release.join()
        writer.close()

    assert texts(found) == [ACME]
    assert found[0].usage_count == 1


def test_searching_a_missing_file_finds_nothing_and_creates_nothing(tmp_path):
    path = tmp_path / 'memory' / 'memory.db'

    assert MemoryStore(path).search('Acme', limit=5) == []
    assert not path.parent.exists()


def test_a_search_of_a_file_that_isnt_a_memory_store_is_refused_and_leaves_it_alone(tmp_path):
    path = tmp_path / 'memory.db'
    path.write_text('Just some notes, not a database.\n')

    with pytest.raises(NotAMemoryStoreError):
        MemoryStore(path).search('notes', limit=5)
    assert path.read_text() == 'Just some notes, not a database.\n'


# The store as #40 made it, before search existed: files like this already exist.
STORE_40 = """
PRAGMA application_id = 1162690887;  -- 0x454D4147, 'EMAG'
CREATE TABLE records (
    id INTEGER PRIMARY KEY AUTOINCREMENT, type TEXT NOT NULL, text TEXT NOT NULL,
    source TEXT NOT NULL, origin TEXT NOT NULL, created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL, usage_count INTEGER NOT NULL
);
CREATE TABLE changes (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, record_id INTEGER NOT NULL,
    action TEXT NOT NULL, before TEXT, after TEXT, why TEXT NOT NULL, by TEXT NOT NULL
);
INSERT INTO records VALUES
    (1, 'rule', 'Archive newsletters from Acme once they are read.', 'user_direct',
     'public', '2026-12-09T10:00:00+00:00', '2026-12-09T10:00:00+00:00', 0);
"""


def test_a_store_made_before_search_existed_can_be_searched_and_added_to(tmp_path):
    path = tmp_path / 'memory.db'
    db = sqlite3.connect(path)
    db.executescript(STORE_40)
    db.close()
    store = MemoryStore(path)

    assert texts(store.search('newsletters', limit=5)) == [ACME]
    remember(store, 'Star mail from Acme support.')
    assert sorted(texts(store.search('Acme', limit=5))) == sorted(
        [ACME, 'Star mail from Acme support.']
    )


# --- the tool, in a triage run (Seam 1) ---


class CloudScript(ScriptedModelClient):
    destination: Destination = 'cloud'


class LocalScript(ScriptedModelClient):
    destination: Destination = 'local'


def call(id: str, name: str, **arguments) -> ToolCall:
    return ToolCall(id=id, name=name, arguments={'reason': 'Check for a rule.', **arguments})


def searches(query: str) -> ToolCall:
    return call('s1', 'search_memory', query=query)


def wants(*calls: ToolCall) -> ModelReply:
    return ModelReply(
        AssistantMessage(text='', tool_calls=calls), StopReason.TOOL_USE, Usage(100, 20)
    )


def says(text: str) -> ModelReply:
    return ModelReply(AssistantMessage(text=text), StopReason.END_TURN, Usage(100, 20))


def triage_with(
    memory: MemoryStore,
    models: list[CloudScript | LocalScript],
    tmp_path: Path,
    search_limit: int = 5,
) -> list[TraceEvent]:
    trace = start_run(tmp_path / 'traces')
    run_triage(
        FixtureProvider(CONTRACT),
        ModelRouter({model.destination: model for model in models}),
        trace,
        ScriptedUser([]),
        memory,
        search_limit=search_limit,
    )
    return read_trace(tmp_path / 'traces', trace.run_id)


def result_sent_in(model: ScriptedModelClient, request: int) -> ToolResult:
    message = model.requests[request - 1].messages[-1]
    assert isinstance(message, ToolResultMessage)
    [result] = message.results
    return result


def test_after_a_search_the_matching_rule_is_in_the_next_request(memory, tmp_path):
    [rule] = [r for r in memory.records() if r.text == INVOICES]
    model = CloudScript([wants(searches('invoice Bob')), says('Done.')])

    triage_with(memory, [model], tmp_path)

    result = result_sent_in(model, 2)
    assert not result.is_error
    assert json.loads(result.content) == {
        'records': [{'id': rule.id, 'type': 'rule', 'source': 'user_direct', 'text': INVOICES}]
    }


def test_a_search_with_no_match_is_an_empty_result_not_an_error(memory, tmp_path):
    model = CloudScript([wants(searches('dentist appointment')), says('Done.')])

    events = triage_with(memory, [model], tmp_path)

    result = result_sent_in(model, 2)
    assert (result.is_error, json.loads(result.content)) == (False, {'records': []})
    [output] = [e.payload for e in events if e.type == 'tool_output']
    assert output['origin'] == 'public'


def test_the_search_limit_caps_the_records_sent(memory, tmp_path):
    model = CloudScript([wants(searches('Acme newsletters')), says('Done.')])

    triage_with(memory, [model], tmp_path, search_limit=1)

    records = json.loads(result_sent_in(model, 2).content)['records']
    assert [record['text'] for record in records] == [ACME]


@pytest.mark.parametrize('query', ['', None])
def test_a_search_needs_a_query(query, memory, tmp_path):
    arguments = {} if query is None else {'query': query}
    model = CloudScript([wants(call('s1', 'search_memory', **arguments)), says('Done.')])

    triage_with(memory, [model], tmp_path)

    result = result_sent_in(model, 2)
    assert result.is_error
    assert json.loads(result.content)['error'] == 'invalid_arguments'


@pytest.mark.parametrize(
    ('query', 'origin'),
    [
        ('Acme newsletters', 'public'),  # the Atlas fact is in memory, but not returned
        ('Atlas project', 'email_content'),
        ('Acme Atlas', 'email_content'),  # the most sensitive among those returned
        ('Priya', 'synthetic'),
    ],
)
def test_a_search_result_has_the_most_sensitive_origin_among_the_records_it_returns(
    query, origin, memory, tmp_path
):
    remember(memory, 'Atlas project mail is confidential.', type='fact', origin='email_content')
    remember(memory, 'Priya is on leave in December.', type='fact', origin='synthetic')
    model = LocalScript([wants(searches(query)), says('Done.')])

    events = triage_with(memory, [model], tmp_path)

    [output] = [e.payload for e in events if e.type == 'tool_output']
    assert output['origin'] == origin


@pytest.mark.parametrize(
    ('origin', 'destinations'),
    [
        ('public', ['cloud', 'cloud', 'cloud']),
        ('synthetic', ['cloud', 'cloud', 'cloud']),
        # Learned from real email: from the search on, the run stays on this machine.
        ('email_content', ['cloud', 'local', 'local']),
    ],
)
def test_the_requests_after_a_search_are_routed_by_what_it_returned(origin, destinations, tmp_path):
    memory = MemoryStore(tmp_path / 'memory.db')
    remember(memory, 'Lunch invitations from Alice get a star.', origin=origin)
    after_search = [wants(call('c2', 'star_email', message_id=LUNCH)), says('Done.')]
    cloud = CloudScript([wants(searches('lunch Alice')), *after_search])
    local = LocalScript(after_search)

    events = triage_with(memory, [cloud, local], tmp_path)

    requests = [e.payload for e in events if e.type == 'model_request']
    assert [request['destination'] for request in requests] == destinations
