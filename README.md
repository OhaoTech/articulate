# NIUA Articulate

Articulated objects written as code, and every one proved in a physics engine.

A cabinet, a chest or a desk is a short Python function of a few sizes. It
writes the same object three ways:

- `model.urdf` for ROS, Isaac and most robot tools
- `model.xml` (MJCF) for MuJoCo
- `model.gltf` for Blender, three.js and game engines (joints in node `extras`)

Mass, centre of mass and inertia are computed from the shapes and a material
density, never typed by hand, so the physics follows the geometry.

Each object also ships **broken on purpose**: the same file with one mistake
people and agents really make (zero mass, swapped joint limits, a part with no
collision, millimetres where metres were meant, a placeholder inertia, two parts
placed into each other). The gate's verdict on the good file and on each broken
one is a repair pair: what went wrong, how the checker saw it, and the fix.

## Proof

CI runs every file through NIUA's `articulated.sim-ready@1` contract: simcheck
(Apache-2.0) loads it in MuJoCo on CPU and runs rest contacts, joint sweeps,
drops, and mass and inertia against the geometry. Good files must pass. Broken
files must fail. The results land in `gate.json` next to the objects.

Simulation only, no hardware tested.

## Use

```bash
python build.py out/                          # the 20 pilot objects + broken variants
python build.py out/ --per-family 200         # + 1,000 generated variants (seeded)
python gate.py out/ path/to/gate_check        # the gate's checker; needs niua-core/sim/requirements.txt
python -m pytest tests                        # pure Python, no physics engine
```

```python
from articulate import build, to_urdf
print(to_urdf(build("drawer-cabinet-02")))
```

## Pilot set

5 families x 4 sizes: drawer cabinets, door cabinets, chests with hinged lids,
cabinets with sliding doors on staggered tracks, desks with a drawer.

## Scenes (in progress)

A scene is a whole small space written as code instead of one object. The first
is `room-door-drawer-01` (`articulate/scenes.py`): a room with a hinged door that
swings into it and a console with a sliding drawer, written as URDF, MJCF and
glTF like any object. It is kept out of the pilot set and the generated catalog.

**Status: in progress. It has not been run through the gate yet, and there is no
receipt.** Nothing here says it passes. What exists is the scene as code, a
byte-stable writer, local tests that the files are well formed and the numbers
are consistent, and CI wiring that will run it. The first run of the
`Articulate (objects through the gate)` job on niua-box is the proof or the
refutation.

```bash
python build.py out/ --scenes                                  # the scene, plus four broken variants
python gate.py out/ path/to/gate_check --sweep ../../niua-core/sim/urdf_sweep.py   # CI only: MuJoCo
```

Four broken variants ship with the scene: `zero_mass`, `inverted_limits` and
`missing_collision` (the same mistakes as the objects, on the door) and
`door_into_console`, a console pushed into the door's swing. At rest nothing
touches, so a rest check cannot see it. Only sweeping the door through its
range can. That variant is expected to collide on `door_hinge` in the joint
sweep; it is not required to fail a contract.

What a green run would mean, and what to read in the job's log (the scene step
prints all of it, and `gate.json` and `sweep.json` hold it):

- the good scene: `PASS` for `urdf.sim-ready@1` on `model.urdf`, and for
  `articulated.sim-ready@1` on `model.urdf` and `model.xml`
- `zero_mass`, `inverted_limits`, `missing_collision`: each fails at least one contract
- the sweep, per joint: `door_hinge` and `drawer_slide` both `collision_free` on
  the good scene; on `broken/door_into_console`, `door_hinge` shows `COLLIDES`
  and `drawer_slide` stays `collision_free`
- any `MISMATCH` line is a red run, and the numbers to quote are the ones the run printed

The sweep is a kinematic range-of-motion check, one joint at a time, collision
geometry only. It is not a physics replay. How a 2.4 m room behaves in simcheck
is untested, and a failure there means the geometry changes, not the contract.
Simulation only, no hardware tested.

## Generated variants

Each family has parameter ranges (`articulate/generate.py`): sizes in whole
centimetres across what real furniture comes in, and 2 to 6 drawers, 1 or 2
doors. Sampling is seeded, so a seed and a count name one exact set. Every
generated object gets the same broken variants and the same checks as the
pilot. PR CI gates the pilot plus 10 per family; the `Articulate full run`
workflow gates any size on demand.

## Bench

50 plain requests (`bench/tasks-v1.jsonl`), 10 per family, from a seed the
dataset does not use. An agent answers each with a URDF. A task passes when
both hold:

- **spec**: it is the object asked for. Overall size within 5 cm or 10%, on
  the floor, the right number of moving joints of the right kind along the
  right axis, each with a useful range.
- **gate**: it passes `articulated.sim-ready@1` in MuJoCo.

```bash
python bench.py score bench/tasks-v1.jsonl my-answers/ path/to/gate_check   # my-answers/<task id>.urdf
python bench.py reference bench/tasks-v1.jsonl ref/                         # our own answers
```

CI holds our own answers to 100%. The two halves catch different things: a
URDF can be the right cabinet and still fail in the physics engine (a
placeholder inertia), or pass the engine and be the wrong cabinet (four
drawers where five were asked for).

### Free leaderboard runs (Groq)

`bench_groq.py` sends the 50 tasks to a model on Groq's free plan
(`openai/gpt-oss-120b` by default, or `openai/gpt-oss-20b`,
`qwen/qwen3.8-27b`), then scores the answers with the bench above. No other
models are accepted.

```bash
export GROQ_API_KEY=...                                       # from the environment only, never stored
python bench_groq.py answer bench/tasks-v1.jsonl runs/         # exit 0 done, 3 stopped early (rerun to resume), 4 rejected
python bench_groq.py score  bench/tasks-v1.jsonl runs/ path/to/gate_check
python bench_groq.py check  bench/tasks-v1.jsonl bench/results path/to/gate_check   # CI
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

Committed runs live in `bench/results/<model>/` (each answer, each raw reply,
`run.json`). CI re-scores every one through the gate and fails if
`bench/results/leaderboard.jsonl` is missing its line or disagrees with what
the gate measures, so a leaderboard line can't be typed in by hand.

### Other providers (Pollinations)

The runner also supports any OpenAI-compatible provider via `--provider pollinations`:

```bash
export POLLINATIONS_API_KEY=...                               # from the environment only, never stored
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --provider pollinations --model <model>
```

Unlike Groq, the model name is not restricted and must be specified via
`--model` or `POLLINATIONS_MODEL`. The base URL defaults to
`https://gen.pollinations.ai/v1` but can be set via `POLLINATIONS_BASE_URL`
or `--base-url`.
The provider is recorded in `run.json` and on the leaderboard line. Pacing
and `--max-tokens` keep their Groq defaults; raise `--max-tokens` for models
that need room to think (the committed deepseek-v4.1-flash run used 32000).

### Feedback Lift: what a retry with feedback buys

The leaderboard grades one try per task. Agents do not stop at one try: they
read what went wrong and try again. Feedback Lift measures how many extra
passes each kind of feedback buys. A task that fails is asked again, up to
`--turns` tries in all (3 by default), and every retry carries the task, the
model's own last URDF and one kind of feedback:

- **none**: only "that URDF failed, try again".
- **mujoco**: only the raw text the sim check printed: simcheck's MuJoCo
  messages and the parser's error. No rule ids, no fixes. When only the spec
  failed, the simulator has nothing to say, and it says so.
- **niua**: NIUA's structured notes, the ones the gate already writes: every
  `articulated.sim-ready@1` failure as rule id, simcheck check, subject,
  expected, got and fix, and the parser's error. No new rules.

No mode sees the bench's own spec failures (size, joint count, joint range).
They are the grader's answer key, not anything the simulator or the gate
reports, and the minimum joint range is not in the task text. A try that
fails only the spec hears only that it failed, in every mode, so mujoco and
niua differ in the form of the same report, not in what it covers.

Turn 1 is exactly the single-try bench request and is asked once for all
three modes, so the modes differ only in what they say after a failure. A
pass is what `bench.py` counts (spec and gate). Each task gets one record per
mode (the turn it passed on or none, the mode, the model, the tokens and
requests used, every try's failing rules), and each (model, mode) gets one
line in `loop-leaderboard.jsonl`: pass@1, pass@turns and the lift between
them.

```bash
export POLLINATIONS_API_KEY=...
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --provider pollinations \
  --model deepseek/deepseek-v4.1-flash --max-tokens 32000 --feedback none,mujoco,niua --gate path/to/gate_check
export GROQ_API_KEY=...
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --feedback none,mujoco,niua --gate path/to/gate_check
python bench_groq.py answer bench/tasks-v1.jsonl runs/ --feedback niua --turns 5 --gate path/to/gate_check
python -m pytest tests/test_bench_loop.py        # fake model, fake checker: no network, no physics engine
```

Without `--feedback`, `answer` is the single-try bench above, unchanged. The
loop takes the same `--provider`, `--model`, `--base-url` and key as the
single-try bench, and every request of a run, turn 1 and every retry, goes to
that one provider and model. It keeps the same pacing (one request at a time,
the minute's token budget when the response headers name one, `Retry-After`,
stop on a daily limit, exit 3 to resume). On Groq a retry is longer than a
first try, so its reply cap shrinks to keep prompt plus reply under the free
tier's 8,000 tokens a minute. Pollinations has no such cap here: a retry keeps
the full `--max-tokens` and hands back the last URDF whole. The provider is
recorded in `run.json` and on every `loop-leaderboard.jsonl` line. Everything
lands in `runs/loop/<model>/` (each try, each raw reply, each check,
`run.json`) and a rerun carries on from there. The `Articulate Feedback Lift`
workflow runs it on niua-box (Pollinations and deepseek-v4.1-flash by
default), keeps its state between runs, and uploads the results as an
artifact:

```bash
gh workflow run articulate-loop.yml \
  -f provider=pollinations -f model=deepseek/deepseek-v4.1-flash -f turns=3 -f feedback=none,mujoco,niua
```

The lift says how much a kind of feedback helps one model fix its own URDF
in a physics engine. The run's log and summary also list every task that
failed turn 1, one line per task and mode, with each try's failing rule ids
(`python bench_loop.py failures runs/`), so a retry that did not fix a file
can be read without the artifact.

**First result** (`bench/results/loop-leaderboard.jsonl`, 2026-11-10):
deepseek-v4.1-flash on Pollinations, 50 tasks, 3 tries. pass@1 is 40/50 in
every mode (turn 1 is shared). pass@3 is 41 with no feedback, 42 with raw
MuJoCo errors and 41 with NIUA's notes. NIUA's notes did not beat raw MuJoCo
errors on this model. The caveat is size: it is a strong model, only 10
tasks failed turn 1, and a difference of one task cannot separate the modes
yet. The next run is gpt-5.4-nano, which fails far more tasks on turn 1 and
so gives the retries much more to fix. Simulation only, no hardware tested.

## Sim-Ready Mesh Compiler (`niua-articulate compile` v0.2.0)

Turn any raw `.glb`, `.obj`, `.stl`, or `.ply` asset into a complete multi-simulator physics bundle (CoACD concave convex hulls, 32³ float32 Signed Distance Field, OpenUSD `UsdPhysics` stage, and MuJoCo MJCF):

```bash
pip install "niua-articulate[usd,compile]"
niua-articulate compile teapot.glb --out compiled_teapot/ --verify --json
```

Outputs inside `compiled_teapot/`:
- `asset.usda` (`PhysicsRigidBodyAPI`, `PhysicsMassAPI`, multi-hull `PhysicsCollisionAPI`)
- `colliders/hull_00.stl .. hull_K.stl` (CoACD decomposed convex hulls preserving cavities)
- `sdf_32.bin` + `sdf_32.json` (`32x32x32` float32 signed distance grid for GPU MPM / continuum fluid coupling)
- `model.xml` (MuJoCo MJCF referencing all decomposed colliders)
- `receipt.json` (convexity metrics, cavity ratio, inertia tensor, and `usd.sim-ready@1` verdict)

## Status

Staging inside the NIUA repo. It will move to its own public repository with
fresh history and an open license (to be chosen) before release. Nothing here
is published yet.
