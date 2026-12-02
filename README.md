# email-agent

An email agent built on a home-built harness: agent loop, tools, hooks, memory, context engineering, and evals. No agent framework.

> **Status:** early. Milestone 0 (foundations) is in progress. The design spec is [issue #3](https://github.com/canyon-velvet/email-agent/issues/3).

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if you don't have it

## Setup

```sh
git clone https://github.com/canyon-velvet/email-agent.git
cd email-agent
uv sync
```

## Run

```sh
uv run email-agent --version
uv run email-agent --help

# List unread inbox messages from the bundled fixture mailbox (fake, Gmail-shaped data)
uv run email-agent inbox --mailbox tests/fixtures/mailboxes/contract
```

## Configure

A run config is a TOML file that picks the mailbox and the model for each role. Copy [`examples/config.toml`](examples/config.toml) and edit the copy. Paths in it are relative to the file itself, so fix `path` if the copy lives in another folder. Unknown keys are errors, so a typo can't be silently ignored.

The Claude API key never goes in the config: it comes only from the `ANTHROPIC_API_KEY` environment variable. Either export it, or keep it in a `.env` file (git ignores it) and load that for each command:

```sh
cp .env.example .env          # then paste your key after ANTHROPIC_API_KEY=
uv run --env-file .env email-agent ...
```

The tests never need a key: they run the real SDK against a fake transport, offline.

## Develop

```sh
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
```

CI runs the lint, a format check, and the tests on every pull request and on every push to `main`.
