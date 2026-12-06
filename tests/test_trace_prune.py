"""Trace retention: `email-agent trace prune` deletes whole runs past a given age (#24).

A run's age comes from the start time in its ID. Tests fix "now": nothing here sleeps, and
no result depends on what the real clock says.
"""

import os
import re
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from email_agent.cli import app
from email_agent.trace import prune_runs, run_started_at, start_run

# Far from the real date, so code that reads the real clock instead of `now` fails here.
NOW = datetime(2025, 3, 15, 12, 0, 0, tzinfo=UTC)


def make_run(trace_dir: Path, started: datetime) -> str:
    """Write a run's trace file as start_run would name it, started at `started`."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    run_id = started.strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    (trace_dir / f'{run_id}.jsonl').write_text('{"seq": 1}\n', encoding='utf-8')
    return run_id


def runs_in(trace_dir: Path) -> set[str]:
    return {p.stem for p in trace_dir.glob('*.jsonl')}


def plain(text: str) -> str:
    """`text` without color codes, which typer adds to usage errors when CI forces color."""
    return re.sub(r'\x1b\[[0-9;]*m', '', text)


# --- run_started_at: a run's start time, from its ID ---


def test_a_run_id_gives_its_start_time_in_utc():
    assert run_started_at('20261101T093005Z-0123abcd') == datetime(
        2026, 11, 1, 9, 30, 5, tzinfo=UTC
    )


def test_the_start_time_is_utc_whatever_the_local_timezone():
    # CI runs in UTC, where reading the time as local time would go unnoticed. A fresh
    # process is the portable way to change the local timezone. '<-08>8' is UTC-8 written
    # out in full, so it needs no timezone data: a missing zone name would fall back to UTC.
    code = (
        'from email_agent.trace import run_started_at\n'
        "print(run_started_at('20261101T093005Z-0123abcd').isoformat())"
    )
    result = subprocess.run(
        [sys.executable, '-c', code],
        env={**os.environ, 'TZ': '<-08>8'},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == '2026-11-01T09:30:05+00:00\n'


def test_start_run_ids_round_trip(tmp_path):
    started = run_started_at(start_run(tmp_path).run_id)

    assert started is not None and started.tzinfo is not None


@pytest.mark.parametrize(
    'name',
    [
        'notes',
        '20261101T093005Z',  # no random suffix
        '20261101T093005-0123abcd',  # no Z: not UTC
        '20261101T093005Z-0123abc',  # suffix too short
        '20261101T093005Z-0123ABCD',  # start_run's suffix is lowercase hex
        '20261301T093005Z-0123abcd',  # month 13
        '20261131T093005Z-0123abcd',  # 31 November
        'x20261101T093005Z-0123abcd',
        '20261101T093005Z-0123abcd.jsonl',
    ],
)
def test_anything_else_is_not_a_run_id(name):
    assert run_started_at(name) is None


# --- prune_runs ---


def test_prune_deletes_runs_older_than_the_age_and_keeps_newer_ones(tmp_path):
    old = make_run(tmp_path, NOW - timedelta(days=45))
    older = make_run(tmp_path, NOW - timedelta(days=400))
    recent = make_run(tmp_path, NOW - timedelta(days=2))

    deleted = prune_runs(tmp_path, timedelta(days=30), now=NOW)

    assert deleted == [older, old]  # oldest first
    assert runs_in(tmp_path) == {recent}


def test_a_run_exactly_at_the_cutoff_is_kept(tmp_path):
    at_cutoff = make_run(tmp_path, NOW - timedelta(days=30))
    just_past = make_run(tmp_path, NOW - timedelta(days=30, seconds=1))

    deleted = prune_runs(tmp_path, timedelta(days=30), now=NOW)

    assert deleted == [just_past]
    assert runs_in(tmp_path) == {at_cutoff}


def test_age_comes_from_the_run_id_not_the_file(tmp_path):
    old = make_run(tmp_path, NOW - timedelta(days=45))
    recent = make_run(tmp_path, NOW - timedelta(days=2))
    # Touched just now, and long ago: neither changes how old the runs are.
    os.utime(tmp_path / f'{old}.jsonl', (NOW.timestamp(), NOW.timestamp()))
    long_ago = (NOW - timedelta(days=999)).timestamp()
    os.utime(tmp_path / f'{recent}.jsonl', (long_ago, long_ago))

    assert prune_runs(tmp_path, timedelta(days=30), now=NOW) == [old]


def test_a_dry_run_reports_the_same_runs_and_deletes_nothing(tmp_path):
    old = make_run(tmp_path, NOW - timedelta(days=45))
    recent = make_run(tmp_path, NOW - timedelta(days=2))

    assert prune_runs(tmp_path, timedelta(days=30), now=NOW, dry_run=True) == [old]
    assert runs_in(tmp_path) == {old, recent}


def test_files_that_are_not_run_traces_are_never_deleted(tmp_path):
    long_ago = (NOW - timedelta(days=400)).strftime('%Y%m%dT%H%M%SZ')
    others = [
        'notes.txt',
        'notes.jsonl',
        f'{long_ago}-0123abcd.json',  # not .jsonl
        f'{long_ago}-0123abcd.jsonl.bak',
        f'{long_ago}.jsonl',  # no suffix
        f'{long_ago}-0123ABCD.jsonl',
        '20251301T000000Z-0123abcd.jsonl',  # month 13
    ]
    for name in others:
        (tmp_path / name).write_text('keep me\n', encoding='utf-8')
    (tmp_path / f'{long_ago}-4567cdef.jsonl').mkdir()  # a folder named like a run
    nested = tmp_path / 'archive'
    nested_run = make_run(nested, NOW - timedelta(days=400))  # only the folder's own runs
    old = make_run(tmp_path, NOW - timedelta(days=400))

    assert prune_runs(tmp_path, timedelta(days=30), now=NOW) == [old]
    for name in others:
        assert (tmp_path / name).read_text(encoding='utf-8') == 'keep me\n'
    assert (tmp_path / f'{long_ago}-4567cdef.jsonl').is_dir()
    assert runs_in(nested) == {nested_run}


def test_a_missing_trace_directory_has_nothing_to_prune(tmp_path):
    missing = tmp_path / 'traces'

    assert prune_runs(missing, timedelta(days=30), now=NOW) == []
    assert not missing.exists()


def test_starting_a_run_deletes_nothing(tmp_path):
    old = make_run(tmp_path, datetime(2000, 1, 1, tzinfo=UTC))

    trace = start_run(tmp_path)

    assert runs_in(tmp_path) == {old, trace.run_id}


# --- the command ---


def prune(*args: str, trace_dir: Path | None, monkeypatch):
    """Run `email-agent trace prune` in-process, at NOW."""
    monkeypatch.setattr('email_agent.cli._now', lambda: NOW)
    where = ['--trace-dir', str(trace_dir)] if trace_dir else []
    return CliRunner().invoke(app, ['trace', 'prune', *args, *where])


def test_the_command_deletes_old_runs_and_says_how_many(tmp_path, monkeypatch):
    make_run(tmp_path, NOW - timedelta(days=45))
    make_run(tmp_path, NOW - timedelta(days=400))
    recent = make_run(tmp_path, NOW - timedelta(days=2))

    result = prune('--older-than', '30d', trace_dir=tmp_path, monkeypatch=monkeypatch)

    assert result.exit_code == 0, result.output
    assert result.stdout == 'Deleted 2 runs.\n'  # the count only
    assert runs_in(tmp_path) == {recent}


def test_the_command_reads_the_real_clock_by_default(tmp_path):
    # Every other command test fixes the time. Whatever today is, a run from 2000 is
    # more than a day old, so this checks only that the real clock works with run times.
    make_run(tmp_path, datetime(2000, 1, 1, tzinfo=UTC))

    result = CliRunner().invoke(
        app, ['trace', 'prune', '--older-than', '1d', '--trace-dir', str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == 'Deleted 1 run.\n'
    assert runs_in(tmp_path) == set()


def test_ages_can_be_given_in_hours(tmp_path, monkeypatch):
    make_run(tmp_path, NOW - timedelta(hours=13))
    recent = make_run(tmp_path, NOW - timedelta(hours=11))

    result = prune('--older-than', '12h', trace_dir=tmp_path, monkeypatch=monkeypatch)

    assert result.exit_code == 0, result.output
    assert result.stdout == 'Deleted 1 run.\n'
    assert runs_in(tmp_path) == {recent}


def test_the_dry_run_lists_what_it_would_delete_and_deletes_nothing(tmp_path, monkeypatch):
    old = make_run(tmp_path, NOW - timedelta(days=45))
    older = make_run(tmp_path, NOW - timedelta(days=400))
    recent = make_run(tmp_path, NOW - timedelta(days=2))

    result = prune('--older-than', '30d', '--dry-run', trace_dir=tmp_path, monkeypatch=monkeypatch)

    assert result.exit_code == 0, result.output
    assert result.stdout == f'{older}\n{old}\nWould delete 2 runs.\n'  # oldest first
    assert runs_in(tmp_path) == {old, older, recent}


def test_it_reads_the_same_default_directory_as_trace_show(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_run(tmp_path / 'traces', NOW - timedelta(days=45))
    recent = make_run(tmp_path / 'traces', NOW - timedelta(days=2))

    result = prune('--older-than', '30d', trace_dir=None, monkeypatch=monkeypatch)

    assert result.exit_code == 0, result.output
    assert runs_in(tmp_path / 'traces') == {recent}


def test_a_missing_trace_directory_deletes_nothing_and_succeeds(tmp_path, monkeypatch):
    result = prune('--older-than', '30d', trace_dir=tmp_path / 'traces', monkeypatch=monkeypatch)

    assert result.exit_code == 0, result.output
    assert result.stdout == 'Deleted 0 runs.\n'
    assert not (tmp_path / 'traces').exists()


@pytest.mark.parametrize(
    'age',
    ['30', '1.5d', '-1d', '0d', '30 days', 'd', '', '9999999999d', '9' * 5000 + 'd'],  # too big
)
def test_an_invalid_age_is_a_short_error_and_deletes_nothing(age, tmp_path, monkeypatch):
    old = make_run(tmp_path, NOW - timedelta(days=400))

    result = prune('--older-than', age, trace_dir=tmp_path, monkeypatch=monkeypatch)

    assert result.exit_code == 2  # a usage error, as for any bad option value
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert '--older-than' in plain(result.output)
    assert runs_in(tmp_path) == {old}


def test_an_age_is_required(tmp_path, monkeypatch):
    old = make_run(tmp_path, NOW - timedelta(days=400))

    result = prune(trace_dir=tmp_path, monkeypatch=monkeypatch)

    assert result.exit_code == 2
    assert runs_in(tmp_path) == {old}
