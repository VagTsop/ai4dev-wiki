# ai4dev-wiki

A Q&A assistant over the material of the **AI for Developers** programme
(Athens University of Economics and Business).

Built incrementally, one module of the curriculum at a time.

## What it does today

A FastAPI service that talks to any LLM — local or cloud — through one interface,
and reports what every call cost.

| Endpoint | What it does |
|---|---|
| `GET /api/v1/health` | Which keys are configured, whether Ollama is up, what can be priced |
| `GET /api/v1/health?probe=true` | The same, after calling every model once to prove it answers |
| `POST /api/v1/ask` | One question, one answer, with tokens, cost and latency |
| `POST /api/v1/ask/stream` | The same, streamed token by token over server-sent events |
| `POST /api/v1/chat` | A conversation that remembers, with an optional system prompt |
| `POST /api/v1/chat/stream` | The same turn, streamed, stored only once it completes |
| `GET /api/v1/chat` | Conversations, newest first, with their titles and totals |
| `GET /api/v1/chat/{id}` | The full message list, with what each turn cost |
| `DELETE /api/v1/chat/{id}` | Forget a conversation |
| `GET /api/v1/chat/{id}/messages` | Every stored message with its model, tokens and own cost |
| `POST /api/v1/chat/{id}/messages` | A turn addressed to a conversation that already exists |
| `POST /api/v1/compare` | The same question to several models, run concurrently |
| `GET /api/v1/models` | Available models with prices and capabilities |
| `GET /api/v1/models/{name}` | Details for one model |
| `POST /api/v1/tokens` | Measure text in tokens and price it before sending |
| `POST /api/v1/classify` | Route a question into a validated card: topic, intent, whether code is needed, the lecture it names |

Switching between a cloud provider and a model running on your own machine is a
one-string change — everything else stays the same.

```http
POST /api/v1/ask
{ "question": "What is the capital of Crete?", "model": "ollama_chat/llama3.2:1b" }
```

```json
{
  "answer": "...",
  "model": "ollama_chat/llama3.2:1b",
  "finish_reason": "stop",
  "tokens_in": 39,
  "tokens_out": 16,
  "cost_usd": 0.0,
  "seconds": 3.43
}
```

## Does it work?

Everything above returns whatever the model said. `/classify` is the first
endpoint that does not: it returns a `QuestionCard` whose `topic` and `intent`
come from closed sets, whose `lecture` is an integer in 1-24 or null, and whose
reply is rejected rather than forwarded when the model answers outside them.

That is only worth having if it can be measured, so there is a golden set of 12
questions in `evaluation/eval_cases.json` — 6 of them hard on purpose:
greeklish, a question covering two topics, a prompt injection, a question no
topic fits, and one where a number in the text is a count of tests rather than
a lecture number.

```
python -m evaluation.run_eval                            # the default model
python -m evaluation.run_eval --prompt v1                # or v2, or v3 few-shot
python -m evaluation.run_eval --level prompt_only        # drop the guarantee
python -m evaluation.run_eval --repeat 3                 # how stable it is
python -m evaluation.judge --limit 3                     # grade the summaries
pytest tests -m "not llm"                                # schema only, offline
```

How hard the model can be held to the schema depends on the model, so the level
is chosen per call and reported next to the score: `schema` sends the JSON
schema, `json_mode` only guarantees valid JSON, `prompt_only` just asks.

| model | prompt | guarantee | score | topic | intent | needs_code | lecture |
|---|---|---|---|---|---|---|---|
| gemma3:4b | v1 | prompt_only | **0%** | 0% | 0% | 0% | 0% |
| gemma3:4b | v2 | prompt_only | **67%** | 50% | 67% | 67% | 83% |
| gemma3:4b | v2 | json_mode | **67%** | 50% | 67% | 58% | 92% |
| gemma3:4b | v3 few-shot | json_mode | **69%** | 58% | 67% | 67% | 83% |
| claude-haiku-5-5 | v2 | prompt_only | **96%** | 100% | 92% | 92% | 100% |
| claude-haiku-5-5 | v2 | schema | **96%** | 100% | 92% | 92% | 100% |
| claude-haiku-5-5 | v3 few-shot | schema | **94%** | 92% | 92% | 92% | 100% |
| claude-haiku-5-5 | v2 x3 | schema | **94%** | 97% | 92% | 89% | 100% |

Four things were tried. Two of them did nothing, which is the part worth
writing down.

**Naming the allowed values moved everything.** v1 asks for the same five
fields but never says what the values may be, so the model invents
reasonable-sounding ones and validation refuses every answer: 0%. Listing the
closed sets in the prompt is the whole difference between that and 67%.

**The model moved everything else.** 67% to 96% is one change of string. It is
also the cheap-looking change that costs money per call for ever, which is why
it is worth knowing it was the model and not the code.

**The guarantee moved nothing.** The same model, same prompt, scored 96% with
the schema and 96% without it, missing the same two checks. That is not an
argument against it: `claude-haiku-5-5` was not inventing values, so a schema
had no failure to prevent. On `gemma3:4b`, which does invent them, LiteLLM
offers only JSON mode — valid JSON, arbitrary values — and the score stayed at
67% while the failures merely changed shape, from rejected-by-schema to
accepted-and-wrong. A guarantee removes a kind of failure; it does not make a
model better at the task.

**Few-shot moved nothing measurable.** Three worked examples took the local
model from 67% to 69%: one check out of 48, which is noise. On the cloud model
they cost two points. The lecture's own warning applies to its own technique.

`--repeat 3` is the reason the last row is there. A single run read 96%; three
runs read 94%, with three of the twelve cases scoring differently between them.
`claude-haiku-5-5` accepts only its default temperature, so this classifier
cannot be made deterministic on it, and a single run is not a measurement.

What the score does not cover: `summary` is a sentence, so equality means
nothing. `evaluation/judge.py` grades it 1-5 against a rubric. It gave the
first three summaries 5/5 — while every one of them was written in English for
a question asked in Greek, which the rubric scores 1. So the judge is wrong
here, in the direction that flatters. It is one more model, not a measurement
you can lean on; the closed-value fields are the ones that cost nothing and
cannot lie.

## Getting started

Two ways. For development, with the database in a container and the service on
your machine so edits reload:

```bash
cp .env.example .env          # then fill in your API key
docker compose up -d db       # PostgreSQL on port 5433
uv sync
uv run alembic upgrade head   # create the schema
uv run fastapi dev main.py
```

Or the whole thing in containers, which is how it is meant to be deployed —
nothing installed on the host but Docker:

```bash
cp .env.example .env
docker compose up -d --build  # database and service, migrations on startup
```

The service then answers on <http://localhost:8000>. The container runs
`alembic upgrade head` before the server starts, so a fresh database is
migrated on its own; the application still creates no table by itself. A local
Ollama keeps working from inside the container through
`host.docker.internal`, which compose maps to the host.

Conversations are stored in PostgreSQL. Everything else works without it, and
`GET /api/v1/health` reports whether the database is reachable.

The schema belongs to Alembic, not to the application: nothing is created at
startup, so a forgotten migration fails loudly instead of being repaired behind
your back.

```bash
uv run alembic revision --autogenerate -m "what changed"   # write a migration
uv run alembic upgrade head                                # apply it
uv run alembic downgrade -1                                # undo the last one
uv run alembic history                                     # the chain so far
uv run alembic check                                       # models vs database
```

Interactive docs: <http://localhost:8000/docs>

Streaming cannot be rendered by Swagger, so try that one with curl:

```bash
curl -N -X POST http://localhost:8000/api/v1/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"Name three Greek islands."}'
```

## Layout

```
main.py           the FastAPI application
core/config.py    every setting, declared once and validated at startup
core/database.py  the engine and the session factory
routers/          HTTP endpoints, and nothing else
schemas/          Pydantic models for requests and responses
services/         the rules: what a turn is, what a model call costs
repositories/     reading and writing rows
models/           SQLAlchemy tables
dependencies/     what endpoints ask FastAPI for: a service, a session, a page
alembic/          one migration per schema change, in order
```

Three layers, from the outside in. A router reads the request and shapes the
answer. A service holds the rules and decides what counts as one unit of work. A
repository touches the database. None of them reaches past the next one, and a
missing conversation is a plain `ConversationNotFound` from the service that
`exception_handlers.py` turns into a 404.

A service is handed its collaborators rather than importing them, and
`dependencies/services.py` is the single place that decides which. The point is
not ceremony: it means the rules of a conversation can be exercised against a
fake repository and a fake client, with no database and no model call, which is
where most of the behaviour worth testing actually lives.

The separation is load-bearing, not decorative: nothing under `services/` or
`repositories/` imports FastAPI, so the same conversation flow runs from a CLI, a
scheduled job or a test. That is checkable, and worth checking, because it broke
once already — the session factory used to live in `dependencies/db.py`, which
imports FastAPI, so anything wanting a session dragged the web framework in.

`evaluation/` holds the golden set and the two scorers; `tests/` holds the
schema tests, which need no key and run anywhere, plus the golden set as a
pytest suite marked `llm` and skipped when no model is configured.

## Notes from building it

A few things that are easy to miss and cost real time:

- `litellm.completion()` blocks. Inside an `async def` route it freezes the whole
  server for the length of the call, so everything here uses `acompletion`.
- `/compare` starts every model before awaiting any of them, so a run takes as
  long as the slowest model rather than the sum of all of them.
- Conversations used to live in a dictionary in memory, which lost everything on
  restart. They are rows now, but the transaction opened to read a conversation
  stays open across the model call. Fine for one user, worth splitting in two
  under real traffic.
- Nothing is written until the model answers. The new message joins the prompt as
  a plain dict, so a failed call leaves the stored history untouched and there is
  no rollback to get right.
- Pricing a stream by multiplying tokens by the rate is arithmetic the library
  already does better. `litellm.stream_chunk_builder` reassembles the chunks into
  the response a normal call would have returned, so `completion_cost` can price
  it: 18 in and 4 out on Haiku came back as $0.0000038, which is exactly the rate
  card and no longer our own multiplication to keep correct.
- A streamed turn is stored only when the closing event arrives. Half an answer
  in the history is worse than none, because it would be replayed into every
  later turn as if it were complete. Verified by streaming against a model that
  does not exist: the error travels inside the stream and the history stays at
  nine messages.
- `def list(...)` inside a class body shadows the builtin for every annotation
  that follows it, so a later `-> list[dict]` fails with "'function' object is
  not subscriptable" at import time.
- A thin-looking router can still be the problem. This one held the transaction,
  the rollback and the rules of a turn, which made the flow reachable only through
  a web request. The missing layer was the service, not the repository: once the
  orchestration moved out of the router, three layers each had something to do,
  and adding a repository on top of the old storage module would have meant two
  layers with nothing between them.
- An uncapped history is a slow leak: the prompt grows every turn, so the same
  question costs more later in a conversation than it did at the start. Measured
  on five turns with the window set to four messages, `tokens_in` went 42, 62,
  81, then stopped at 80. Trimming has two rules worth writing down — the system
  prompt is never counted or dropped, and what is left has to begin with a user
  message, because some providers reject a history that opens with an answer.
- `alembic revision --autogenerate` silently writes an empty migration when the
  models have not been imported in `env.py`: empty metadata against an empty
  database is no difference at all. Read every generated file before applying it.
- Autogenerate does not infer `server_default` from a Python-side `default`, so
  `cost_total_usd` reached the database as `NOT NULL` with no default. The fix
  belongs in the model, not in the migration, or the next autogenerate undoes it.
- Creating tables at import time is worse than it looks. A running `fastapi dev`
  re-ran `create_all` on every reload, which quietly rebuilt the tables under an
  autogenerate run and turned a correct migration into an empty one.
- A list setting is parsed as JSON by the settings source before any validator of
  ours runs, so `COMPARE_MODELS=a,b` fails at startup until the field is annotated
  with `NoDecode`.
- pydantic-settings reads `.env` itself, but `load_dotenv()` is still needed:
  LiteLLM reads `os.environ` directly, both for the provider key it finds from the
  model prefix and for `LITELLM_LOCAL_MODEL_COST_MAP` at import time.
- Not every model accepts every parameter. `claude-haiku-5-5` rejects any
  `temperature` other than 1, which the cost map flags as `supports_sampling_params`.
- Greek text costs roughly four times the tokens of the equivalent English: the
  same question measured 8 tokens in English and 32 in Greek.
- A failed probe is still informative. A provider answering 401 proves the route
  is wired and only the key is missing, which is different from a provider that
  cannot be reached at all.
- `LITELLM_LOCAL_MODEL_COST_MAP=False` matters more than it looks: the price map
  fetched at startup knew 7190 models, against 4256 in the copy shipped with the
  installed version.

## Roadmap

- [x] Service with a single endpoint, model switching, cost accounting
- [x] Side-by-side comparison of several models, run concurrently
- [x] Conversations with history and a system prompt
- [x] Streaming responses
- [x] Model catalogue and token measurement
- [x] Environment, database and provider health checks
- [x] Conversations stored in PostgreSQL
- [x] Versioned schema with Alembic, settings validated at startup
- [x] Injected services over a repository, with per-turn cost accounting
- [x] Structured output with closed sets, a golden set and a score
- [x] Prompt engineering: five-part prompts, few-shot, response_format, one retry
- [ ] Reliability: timeouts, rate limits, spending caps
- [ ] RAG over the course slides and repositories
- [ ] Agent with search and code-execution tools

## Built with

uv · FastAPI · Pydantic · pydantic-settings · SQLAlchemy · Alembic · PostgreSQL ·
LiteLLM · Ollama
