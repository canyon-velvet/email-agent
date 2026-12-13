"""The run config: one TOML file picks the mailbox and each role's model (#14)."""

import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

from email_agent.config import ConfigError, load_config, make_model_client, open_mailbox
from email_agent.mail import FixtureProvider
from email_agent.model import ModelAuthError
from email_agent.model.claude_client import ClaudeClient

EXAMPLE = Path(__file__).parent.parent / 'examples' / 'config.toml'
SECRET = 'sk-ant-api03-pasted-by-mistake'


def config_text(
    mailbox: Path | str, model: str = 'claude-opus-5-5', memory: str = 'memory/memory.db'
) -> str:
    # TOML literal strings ('...') take a path as is, backslashes and all.
    return f"""
[mail]
provider = 'fixture'
path = '{mailbox}'

[models.agent]
provider = 'claude'
model = '{model}'

[memory]
path = '{memory}'
"""


def write(directory: Path, text: str) -> Path:
    path = directory / 'config.toml'
    path.write_text(text, encoding='utf-8')
    return path


def config_error(path: Path) -> ConfigError:
    with pytest.raises(ConfigError) as raised:
        load_config(path)
    return raised.value


def traceback_of(error: BaseException) -> str:
    """The traceback as it would print, with every chained cause."""
    return ''.join(traceback.format_exception(error))


def test_a_config_picks_the_mailbox_and_the_agents_model(contract_mailbox, tmp_path):
    config = load_config(write(tmp_path, config_text(contract_mailbox)))

    assert config.mail.provider == 'fixture'
    assert config.mail.path.resolve() == contract_mailbox.resolve()
    assert config.models.agent.provider == 'claude'
    assert config.models.agent.model == 'claude-opus-5-5'
    assert config.memory.search_limit == 5  # the default


def test_the_memory_writer_defaults_to_claude_haiku(contract_mailbox, tmp_path):
    config = load_config(write(tmp_path, config_text(contract_mailbox)))

    assert (config.models.memory_writer.provider, config.models.memory_writer.model) == (
        'claude',
        'claude-haiku-5-5',
    )


def test_a_config_may_set_the_memory_writers_model(contract_mailbox, tmp_path):
    text = config_text(contract_mailbox) + (
        "\n[models.memory_writer]\nprovider = 'claude'\nmodel = 'claude-sonnet-5-5'\n"
    )

    config = load_config(write(tmp_path, text))

    assert config.models.memory_writer.model == 'claude-sonnet-5-5'
    assert config.models.agent.model == 'claude-opus-5-5'  # each role has its own


def test_a_config_may_set_how_many_records_a_memory_search_returns(contract_mailbox, tmp_path):
    text = config_text(contract_mailbox) + 'search_limit = 12\n'

    assert load_config(write(tmp_path, text)).memory.search_limit == 12


def test_a_relative_mailbox_path_is_relative_to_the_config_file(
    contract_mailbox, tmp_path, monkeypatch
):
    folder = tmp_path / 'setup'
    shutil.copytree(contract_mailbox, folder / 'mailbox')
    path = write(folder, config_text('mailbox'))
    monkeypatch.chdir(tmp_path)  # not the config's folder

    config = load_config(path)

    assert config.mail.path.resolve() == (folder / 'mailbox').resolve()


def test_the_mailbox_factory_opens_the_configured_mailbox(contract_mailbox, tmp_path):
    # A mailbox unlike the contract one: its two newest unread messages only.
    newest = FixtureProvider(contract_mailbox).list_unread()[:2]
    shutil.copytree(contract_mailbox, tmp_path / 'mailbox')
    index = tmp_path / 'mailbox' / 'messages.json'
    kept = [m for m in json.loads(index.read_text()) if m['id'] in {s.id for s in newest}]
    index.write_text(json.dumps(kept))
    config = load_config(write(tmp_path, config_text('mailbox')))

    mailbox = open_mailbox(config.mail)

    assert isinstance(mailbox, FixtureProvider)
    assert mailbox.list_unread() == newest


def test_the_model_factory_makes_a_claude_client_for_the_configured_model(
    contract_mailbox, tmp_path, monkeypatch
):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-test')
    made_for = []
    make_claude = ClaudeClient.__init__

    def recording(self, model, **options):
        made_for.append((model, options))
        make_claude(self, model, **options)

    monkeypatch.setattr(ClaudeClient, '__init__', recording)
    config = load_config(write(tmp_path, config_text(contract_mailbox, 'claude-sonnet-5-5')))

    client = make_model_client(config.models.agent)

    assert isinstance(client, ClaudeClient)
    assert made_for == [('claude-sonnet-5-5', {})]  # and the client's own max_tokens


def test_the_model_factory_still_needs_the_key_from_the_environment(
    contract_mailbox, tmp_path, monkeypatch
):
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    config = load_config(write(tmp_path, config_text(contract_mailbox)))

    with pytest.raises(ModelAuthError, match='ANTHROPIC_API_KEY'):
        make_model_client(config.models.agent)


def test_importing_the_config_does_not_load_the_sdk():
    # The SDK takes seconds to import, and only a Claude client needs it: the CLI's other
    # commands load the config module without paying for it.
    code = 'import sys, email_agent.config; print("anthropic" in sys.modules)'
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)

    assert (result.returncode, result.stdout.strip()) == (0, 'False'), result.stderr


def test_the_example_config_opens_the_fixture_mailbox_with_claude(contract_mailbox, monkeypatch):
    monkeypatch.chdir(EXAMPLE.parent.parent / 'src')  # anywhere but the example's folder

    config = load_config(EXAMPLE)

    assert (
        open_mailbox(config.mail).list_unread() == FixtureProvider(contract_mailbox).list_unread()
    )
    assert (config.models.agent.provider, config.models.agent.model) == (
        'claude',
        'claude-haiku-5-5',
    )
    assert (config.models.memory_writer.provider, config.models.memory_writer.model) == (
        'claude',
        'claude-haiku-5-5',
    )


def test_a_relative_config_path_still_gives_an_absolute_mailbox_path(contract_mailbox, monkeypatch):
    repo = EXAMPLE.parent.parent
    monkeypatch.chdir(repo)
    config = load_config(Path('examples') / 'config.toml')
    monkeypatch.chdir(repo / 'src')  # moving later must not move the mailbox

    assert config.mail.path.is_absolute()
    assert open_mailbox(config.mail).list_unread() == (
        FixtureProvider(contract_mailbox).list_unread()
    )


def test_a_mailbox_path_may_start_from_the_home_folder(contract_mailbox, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    shutil.copytree(contract_mailbox, tmp_path / 'mailbox')
    (tmp_path / 'setup').mkdir()

    config = load_config(write(tmp_path / 'setup', config_text('~/mailbox')))

    assert config.mail.path.resolve() == (tmp_path / 'mailbox').resolve()


def test_a_relative_memory_path_is_relative_to_the_config_file(contract_mailbox, tmp_path):
    (tmp_path / 'setup').mkdir()

    config = load_config(write(tmp_path / 'setup', config_text(contract_mailbox)))

    assert config.memory.path.is_absolute()
    assert config.memory.path == (tmp_path / 'setup' / 'memory' / 'memory.db').resolve()


def test_a_memory_path_may_start_from_the_home_folder(contract_mailbox, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))

    config = load_config(write(tmp_path, config_text(contract_mailbox, memory='~/memory.db')))

    assert config.memory.path == (tmp_path / 'memory.db').resolve()


def test_a_missing_config_file_is_named(tmp_path):
    path = tmp_path / 'nowhere.toml'

    assert str(path) in str(config_error(path))


@pytest.mark.parametrize('kind', ['a-folder', 'not-utf-8', 'no-permission'])
def test_a_config_that_cannot_be_read_as_text_is_named(tmp_path, kind):
    path = tmp_path / 'config.toml'
    if kind == 'a-folder':
        path.mkdir()
    elif kind == 'not-utf-8':
        path.write_bytes(b"[mail]\nprovider = '\xff'\n")
    else:
        if os.geteuid() == 0:
            pytest.skip('root can read any file')
        path.write_text('[mail]\n')
        path.chmod(0)

    assert str(path) in str(config_error(path))


def test_a_toml_syntax_error_names_the_file_and_the_line(tmp_path):
    path = write(tmp_path, "[mail]\nprovider = 'fixture'\npath =\n")

    message = str(config_error(path))

    assert str(path) in message
    assert 'line 3' in message


VALID_MAIL = "[mail]\nprovider = 'fixture'\npath = '{mailbox}'\n"
VALID_AGENT = "[models.agent]\nprovider = 'claude'\nmodel = 'claude-opus-5-5'\n"
VALID_MEMORY = "[memory]\npath = 'memory/memory.db'\n"


# Each config is valid but for the problem named in its ID.
@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        pytest.param(
            VALID_MAIL + "pathh = 'x'\n" + VALID_AGENT + VALID_MEMORY,
            ['mail.pathh'],
            id='unknown-key',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT.replace('agent', 'agnet') + VALID_MEMORY,
            ['models.agnet', 'models.agent'],  # the misspelled role, and the missing one
            id='misspelled-role',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT + VALID_MEMORY + "[router]\npolicy = 'strict'\n",
            ['router'],
            id='unknown-table',
        ),
        pytest.param(
            VALID_MAIL.replace("'fixture'", "'gmail'") + VALID_AGENT + VALID_MEMORY,
            ['mail.provider', 'fixture'],  # what is allowed
            id='unknown-mail-provider',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT.replace("'claude'", "'openai'") + VALID_MEMORY,
            ['models.agent.provider', 'claude'],
            id='unknown-model-provider',
        ),
        pytest.param(
            VALID_MAIL + "[models.agent]\nprovider = 'claude'\n" + VALID_MEMORY,
            ['models.agent.model'],
            id='missing-model',
        ),
        pytest.param(
            VALID_MAIL
            + VALID_AGENT
            + VALID_AGENT.replace('agent', 'memory_writer').replace("'claude'", "'openai'")
            + VALID_MEMORY,
            ['models.memory_writer.provider', 'claude'],
            id='unknown-memory-writer-provider',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT.replace("'claude-opus-5-5'", "''") + VALID_MEMORY,
            ['models.agent.model'],
            id='blank-model',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT.replace("'claude-opus-5-5'", "'   '") + VALID_MEMORY,
            ['models.agent.model'],
            id='whitespace-model',
        ),
        pytest.param(VALID_AGENT + VALID_MEMORY, ['mail'], id='missing-mail'),
        pytest.param(
            VALID_MAIL.replace('{mailbox}', 'no-such-mailbox') + VALID_AGENT + VALID_MEMORY,
            ['mail.path', 'no-such-mailbox'],
            id='missing-mailbox',
        ),
        pytest.param(
            # A blank path would be the config's folder.
            VALID_MAIL.replace('{mailbox}', '') + VALID_AGENT + VALID_MEMORY,
            ['mail.path'],
            id='blank-mailbox-path',
        ),
        pytest.param(
            VALID_MAIL.replace('{mailbox}', '{mailbox}/messages.json') + VALID_AGENT + VALID_MEMORY,
            ['mail.path', 'messages.json'],
            id='mailbox-is-a-file',
        ),
        pytest.param(
            VALID_MAIL.replace('{mailbox}', '~nosuchuser-xyz/mailbox') + VALID_AGENT + VALID_MEMORY,
            ['mail.path', 'nosuchuser-xyz'],  # '~name' is that user's home: a slash forgotten
            id='unknown-home',
        ),
        pytest.param(VALID_MAIL + VALID_AGENT, ['memory'], id='missing-memory'),
        pytest.param(
            # A blank path would be the config's folder, which can't be a memory file.
            VALID_MAIL + VALID_AGENT + VALID_MEMORY.replace("'memory/memory.db'", "''"),
            ['memory.path'],
            id='blank-memory-path',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT + VALID_MEMORY.replace('memory/', '~nosuchuser-xyz/'),
            ['memory.path', 'nosuchuser-xyz'],
            id='unknown-home-memory',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT + VALID_MEMORY + 'search_limit = 0\n',
            ['memory.search_limit'],
            id='search-limit-zero',
        ),
        pytest.param(
            VALID_MAIL + VALID_AGENT + VALID_MEMORY + "search_limit = 'many'\n",
            ['memory.search_limit'],
            id='search-limit-not-a-number',
        ),
    ],
)
def test_a_bad_config_names_the_file_and_each_bad_field(contract_mailbox, tmp_path, text, expected):
    path = write(tmp_path, text.replace('{mailbox}', str(contract_mailbox)))

    message = str(config_error(path))

    assert str(path) in message
    problems = message.replace(str(path), '')  # so a field name can't match the file's path
    for fragment in expected:
        assert fragment in problems


def test_every_problem_is_reported_at_once(contract_mailbox, tmp_path):
    text = config_text(contract_mailbox).replace(
        "provider = 'claude'", "provider = 'claude'\ntemperature = 0"
    )
    text = text.replace(f"path = '{contract_mailbox}'", f"pathh = '{contract_mailbox}'")

    problems = str(config_error(write(tmp_path, text)))

    assert 'models.agent.temperature' in problems
    assert 'mail.pathh' in problems
    assert 'mail.path' in problems.replace('mail.pathh', '')  # now missing


@pytest.mark.parametrize(
    ('table', 'key', 'field'),
    [
        ('[models.agent]', 'api_key', 'models.agent.api_key'),
        ('[mail]', 'Api_Key', 'mail.Api_Key'),
        ('', 'ANTHROPIC_API_KEY', 'ANTHROPIC_API_KEY'),
        ('[models.agent]', 'token', 'models.agent.token'),
    ],
)
def test_a_key_pasted_into_the_config_is_refused_without_repeating_it(
    contract_mailbox, tmp_path, table, key, field
):
    # The API key comes only from the environment. One pasted into the config, under any
    # name and at any level, is an unknown field: named in the error, its value never shown.
    text = config_text(contract_mailbox)
    line = f"{key} = '{SECRET}'\n"
    text = text.replace(f'{table}\n', f'{table}\n{line}') if table else line + text

    error = config_error(write(tmp_path, text))

    assert field in str(error)
    assert SECRET not in traceback_of(error)
