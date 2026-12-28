# Bench

50 plain requests (`tasks-v1.jsonl`), 10 per family, from a seed the
dataset does not use. A model answers each with a URDF. A task passes when
both hold:

- **spec**: it is the object asked for. Overall size within 5 cm or 10%, on
  the floor, the right number of moving joints of the right kind along the
  right axis, each with a useful range.
- **gate**: it passes `articulated.sim-ready@1` in MuJoCo.

The two halves catch different things: a URDF can be the right cabinet and
still fail in the physics engine (a placeholder inertia), or pass the engine
and be the wrong cabinet (four drawers where five were asked for).

Simulation only, no hardware tested.

## Results so far

One try per task, from [`results/leaderboard.jsonl`](results/leaderboard.jsonl):

| Model | Date | Passed | Right object (spec) | Passed physics (gate) |
|---|---|---|---|---|
| deepseek/deepseek-v4.1-flash | 2026-11-06 | 40 of 50 | 48 | 42 |
| openai/gpt-oss-120b | 2026-11-05 | 5 of 50 | 15 | 8 |
| openai/gpt-5.4-nano | 2026-11-06 | 0 of 50 | 4 | 2 |

The runs used different providers and reply limits. The settings are in each
line of the file. Every answer and every raw reply is in `results/<model>/`.

## What you can run, and what is internal

Run commands from the root of the repo. This one works in a fresh clone and
writes our own answers to the 50 tasks:

```bash
python bench.py reference bench/tasks-v1.jsonl ref/
```

**Scoring is internal for now.** It calls `gate_check`, NIUA's own checker
program, which is not in this repo. Commands with `path/to/gate_check` are
listed so you can see how the numbers were made. "Internal CI" below means
NIUA's own CI, not the public one.

```bash
# internal: needs gate_check
python bench.py score bench/tasks-v1.jsonl my-answers/ path/to/gate_check   # my-answers/<task id>.urdf
```

You can still check the physics half of any answer with the public tool:

```bash
niua-articulate check ref/bench-chest-g0001.urdf
```

## Asking a model (Groq)

`bench_groq.py` sends the 50 tasks to a model on Groq's free plan
(`openai/gpt-oss-120b` by default, or `openai/gpt-oss-20b`,
`qwen/qwen3.8-27b`). No other Groq models are accepted. You need your own key.

```bash
export GROQ_API_KEY=...                                       # from the environment only, never stored
python bench_groq.py answer bench/tasks-v1.jsonl runs/         # exit 0 done, 3 stopped early (rerun to resume), 4 rejected
# internal: needs gate_check
python bench_groq.py score  bench/tasks-v1.jsonl runs/ path/to/gate_check
python bench_groq.py check  bench/tasks-v1.jsonl bench/results path/to/gate_check
```

The free plan allows 1,000 requests a day and 8,000 tokens a minute per
model, so the runner sends one request at a time, at least 20 s apart, caps
each reply at 7,500 tokens, and after each reply waits for the minute's token
budget to refill when the headers say it is low. `Retry-After` is honoured.
When the provider asks for a long wait (a daily limit), the run stops and the
next run carries on from the first unanswered task. gpt-oss models run with
`reasoning_effort` low so their thinking leaves room for the URDF; reasoning
a model writes inline (`<think>...</think>`) is never scored as the answer.
If a reply is cut off (`finish_reason=length`) without a complete URDF, the
runner sends one retry asking for just the code block. The settings are kept
in `run.json` and copied to the leaderboard line. `score` refuses an unfinished
run (pass `--partial` to see one anyway) and keeps exactly one line per model
in `leaderboard.jsonl`.

The internal CI job re-scores every committed run and fails if
`results/leaderboard.jsonl` disagrees with what the checker measures.

## Other providers (Pollinations)

The runner also supports any OpenAI-compatible provider via `--provider pollinations`:

```bash
export POLLINATIONS_API_KEY=...                               # from the environment only, never stored
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --provider pollinations --model <model>
```

Unlike Groq, the model name is not restricted and must be specified via
`--model` or `POLLINATIONS_MODEL`. The base URL defaults to
`https://gen.pollinations.ai/v1` but can be set via `POLLINATIONS_BASE_URL`
or `--base-url`. The provider is recorded in `run.json` and on the leaderboard
line. Pacing and `--max-tokens` keep their Groq defaults; raise `--max-tokens`
for models that need room to think (the committed deepseek-v4.1-flash run used
32000).

## Feedback Lift: what a retry with feedback buys

The leaderboard grades one try per task. Agents do not stop at one try: they
read what went wrong and try again. Feedback Lift measures how many extra
passes each kind of feedback buys. A task that fails is asked again, up to
`--turns` tries in all (3 by default), and every retry carries the task, the
model's own last URDF and one kind of feedback:

- **none**: only "that URDF failed, try again".
- **mujoco**: only the raw text the sim check printed: simcheck's MuJoCo
  messages and the parser's error. No rule ids, no fixes. When only the spec
  failed, the simulator has nothing to say, and it says so.
- **niua**: NIUA's structured notes: every `articulated.sim-ready@1` failure as
  rule id, simcheck check, subject, expected, got and fix, and the parser's
  error. No new rules.

No mode sees the bench's own spec failures (size, joint count, joint range).
They are the grader's answer key, not anything the simulator or the gate
reports, and the minimum joint range is not in the task text. A try that
fails only the spec hears only that it failed, in every mode, so mujoco and
niua differ in the form of the same report, not in what it covers.

Turn 1 is exactly the single-try bench request and is asked once for all
three modes, so the modes differ only in what they say after a failure. Each
(model, mode) gets one line in `loop-leaderboard.jsonl`: pass@1, pass@turns
and the lift between them.

**First result** ([`results/loop-leaderboard.jsonl`](results/loop-leaderboard.jsonl),
2026-11-10): deepseek-v4.1-flash on Pollinations, 50 tasks, 3 tries. pass@1 is
40/50 in every mode (turn 1 is shared). pass@3 is 41 with no feedback, 42 with
raw MuJoCo errors and 41 with NIUA's notes. NIUA's notes did not beat raw
MuJoCo errors on this model. The caveat is size: only 10 tasks failed turn 1,
and a difference of one task cannot separate the modes.

```bash
# internal: needs gate_check
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --provider pollinations \
  --model deepseek/deepseek-v4.1-flash --max-tokens 32000 --feedback none,mujoco,niua --gate path/to/gate_check
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --feedback none,mujoco,niua --gate path/to/gate_check
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --feedback niua --turns 5 --gate path/to/gate_check
```

The loop's own tests use a fake model and a fake checker, so they need no
network and no physics engine:

```bash
python -m pytest tests/test_bench_loop.py
```

Without `--feedback`, `answer` is the single-try bench above, unchanged. The
loop takes the same `--provider`, `--model`, `--base-url` and key as the
single-try bench, and every request of a run, turn 1 and every retry, goes to
that one provider and model. It keeps the same pacing (one request at a time,
the minute's token budget when the response headers name one, `Retry-After`,
stop on a daily limit, exit 3 to resume). On Groq a retry is longer than a
first try, so its reply cap shrinks to keep prompt plus reply under the free
tier's 8,000 tokens a minute. Pollinations has no such cap here: a retry keeps
the full `--max-tokens` and hands back the last URDF whole. Everything lands in
`runs/loop/<model>/` (each try, each raw reply, each check, `run.json`) and a
rerun carries on from there. `python bench_loop.py failures runs/` lists every
task that failed turn 1, with each try's failing rule ids.
