# email-agent

An email agent on a home-built harness from scratch: agent loop, tools, context management, memory, privacy routing (real email stays on a local model), and evals.

> **Status:** in progress. Milestones 0 (foundations) and 1 (agent core and baseline triage) are done, apart from the eval runner ([#16](https://github.com/canyon-velvet/email-agent/issues/16), [#17](https://github.com/canyon-velvet/email-agent/issues/17)). Milestone 2 (asking the user, and memory) is underway. The design spec, with every milestone, is [issue #3](https://github.com/canyon-velvet/email-agent/issues/3).

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if you don't have it
- macOS or Linux: memory's lock, which keeps two memory writers apart, uses `fcntl`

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

A run config is a TOML file that picks the mailbox, the model for each role, and where memory is kept. Copy [`examples/config.toml`](examples/config.toml) and edit the copy. Paths in it are relative to the file itself, so fix `mail.path` and `memory.path` if the copy lives in another folder. A wrong `mail.path` is an error, but a wrong `memory.path` just starts a new, empty memory there. Unknown keys are errors, so a typo can't be silently ignored.

The Claude API key never goes in the config: it comes only from the `ANTHROPIC_API_KEY` environment variable. Either export it, or keep it in a `.env` file (git ignores it) and load that for each command:

```sh
cp .env.example .env          # then paste your key after ANTHROPIC_API_KEY=
uv run --env-file .env email-agent ...
```

The tests never need a key: they run the real SDK against a fake transport, offline.

## Triage

Triage the unread mail with the configured model:

```sh
uv run --env-file .env email-agent triage --config examples/config.toml
```

It prints the model's summary (one line per message: what it did, and why), then what actually changed (labels added and removed, drafts created), then the rules it learned from your answers, then the run ID. `uv run email-agent trace show <run-id>` shows every step of that run: each request, reply, and tool call with its reason. Drafts are never sent, and the fixture mailbox keeps changes in memory only, so every run starts from the same mail.

When the right action for a message is your choice and the message doesn't make it clear, the agent may stop and ask you one question, shown under the message's sender and subject. Type your answer and press Enter; the trace keeps both. Questions go to stderr, so you still see them when you send the report to a file. With no terminal (under cron, or with piped input) or at the end of input (Ctrl-D), no one can answer: the agent is told so, and told not to ask again in this run.

## Memory

Memory keeps rules between runs, in one SQLite file: `memory.path` in the config. The example config keeps it in `memory_db/`, which git ignores, since memory can hold what your mail says. The file is created on the first write. Add a rule in your own words, list what memory holds, correct or delete a record by its ID, and see every change:

```sh
uv run email-agent memory add "Archive newsletters from Acme once they are read." --config examples/config.toml
uv run email-agent memory list --config examples/config.toml
uv run email-agent memory edit 1 "Archive newsletters from Acme, unless they mention invoices." --config examples/config.toml
uv run email-agent memory delete 1 --config examples/config.toml
uv run email-agent memory log --config examples/config.toml
```

`memory add` prints the new rule's ID. `memory list` shows each record's ID, type (`rule` or `fact`), source (`user_direct` for what you typed or answered, `email_derived` for what the agent read in mail), and text. `memory edit` replaces a record's text and `memory delete` removes it; both print what the record said, and an ID that isn't in memory changes nothing. An edit keeps the record's ID, type, source and origin, and a deleted record's ID is never used again. Every change goes into a change log in the same file, and `memory log` shows it newest first: when, what changed, by whom (a command, or the run that learned it), why, and the record's text before and after. So an edit's old text, and a deleted record's text, stay in the log, and `memory log` still shows them; nothing erases the log yet.

Triage searches memory before acting on each message, follows a rule that matches, and asks you only when memory has no answer. A search matches records by keyword (any of its words, ignoring case and word endings, such as "newsletter" and "newsletters"), best match first, up to `memory.search_limit` records (default 5). If a search returns anything that came from real email, the rest of that run stays on the local model, or stops if none is configured: nothing from real email goes to the cloud.

After a run, the memory writer turns your answers into rules, so the agent won't ask again. It runs on its own model, `models.memory_writer` (Claude Haiku 5.5 unless the config sets it). It's sent your answers, the agent's questions, and each message's sender and subject, not the messages themselves; a blank answer counts as none. Each rule must cite one of your answers; any other is rejected, and so is all of a reply that doesn't fit the expected shape.

The writer then searches memory for rules like each one, as triage searches memory, and adds each rule that finds none. Facts read in email are left out: the writer never shows or changes them. For the rest, a second request shows the model each rule with the rules its search found, and the model chooses one operation for each: add the rule; update one of those rules in place, keeping its ID, when your answer refines it; delete one when your answer withdraws it, such as "stop archiving CI emails"; or change nothing, when memory already holds the rule. An update or delete that names a rule not shown with it is rejected, and so is a second operation for the same rule, and a rule the reply leaves out. So is an update or delete of a rule that changed after it was shown, as by your `memory edit` while the writer waited for its model: your edit stands. A second reply that doesn't fit its shape changes nothing more. One writer learns into memory at a time: a second, such as `memory learn` while `triage` still learns from the same run, waits, then finds the run learned from. The writer's searches don't raise usage counts, since it compares rules rather than using them. `triage` prints each change as `Learned rule <id>: <text>`, `Updated rule <id>: <new text>`, or `Deleted rule <id>: <the text it had>`. Each operation, and each rejection, goes into the trace, and each change into the change log with the answer it came from, so `memory log` keeps an updated rule's old text and a deleted rule's text.

A question may quote anything the agent read, so if the run read real email, in the mailbox or found in memory, the writer's requests go only to a local model, and the rules it writes count as real email too. The second request also counts the records it shows, so a rule rewritten after seeing a record from real email counts as real email. A reply in words, with no tool call, gets one reminder to make the call: a model may say there's nothing to save, and some models, such as Claude Sonnet 5.5, can't be made to call a tool. If the writer fails, or its model replies with something it can't use, the run's changes still stand: `triage` prints them, any rules the writer stored before it failed, and the run ID, then the error and the command to try again, and exits 1.

The writer learns from each run once. When it finishes, memory marks the run, so learning from it again changes nothing. A run that stopped before the writer ran, or whose writer failed, isn't marked, so its answers aren't lost: learn from them later with `memory learn`. `triage` prints the command when the writer fails, or when the run fails after you answered; if `triage` was killed, as by Ctrl-C, a run's ID is the name of its file in the trace directory. The writer may drop a rule: one that cites no answer, that the second reply leaves out, or whose operation the code refuses. The run is still marked, since learning again would repeat the changes it did make, so `triage` and `memory learn` print each dropped rule and why, after the rules they learned; add one you want with `memory add`.

```sh
uv run email-agent memory learn <run-id> --config examples/config.toml
```

It runs the writer on that run's trace and prints what it learned, as `triage` does. Its requests go into a run of its own, whose ID it prints; that run's trace starts by naming the run it learned from, and the change log credits the rules to the run you learned from. On a run already learned from, it prints `Already learned from run <run-id>: nothing changed.`, and on one without answers, that there's nothing to learn; neither sends anything or starts a run. If the process dies after the writer's last change but before the mark, the next try repeats the learning: a rule already added is shown to the model as stored, but a withdrawal, whose rule is already gone, is added as a rule.

## Trace retention

Each run's trace is kept in `traces/` (git-ignored). Once the agent reads real mail, traces hold its content in plain text, so delete them when you no longer need them:

```sh
uv run email-agent trace prune --older-than 30d --dry-run   # list the runs it would delete
uv run email-agent trace prune --older-than 30d             # delete them
```

Ages are whole days or hours (`30d`, `12h`). A run's age comes from the start time in its ID. Only run traces are deleted, never other files in the folder, and nothing is deleted unless you run this command.

## Develop

```sh
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
```

CI runs the lint, a format check, and the tests on every pull request and on every push to `main`.
