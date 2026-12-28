# NIUA Articulate

Articulated objects written as code, and every one proved in a physics engine.

![A drawer cabinet, a door cabinet, a chest, a cabinet with sliding doors and a desk, each with its moving parts open](media/pilot-objects.png)

*One object from each family, drawn from its own `model.urdf`. The moving parts
are orange and opened. The colours are for the picture only.*

A cabinet, a chest or a desk is a short Python function of a few sizes. It
writes the same object four ways:

- `model.urdf` for ROS, Isaac and most robot tools
- `model.xml` (MJCF) for MuJoCo
- `model.usda` (OpenUSD with `UsdPhysics`)
- `model.gltf` for Blender, three.js and game engines (joints in node `extras`)

Mass, centre of mass and inertia are computed from the shapes and a material
density, never typed by hand, so the physics follows the geometry.

Each object also ships **broken on purpose**: the same file with one mistake
people and agents really make (zero mass, swapped joint limits, a part with no
collision, millimetres where metres were meant, a placeholder inertia, two parts
placed into each other). The verdict on the good file and on each broken one is
a repair pair: what went wrong, how the checker saw it, and the fix.

Simulation only, no hardware tested.

## Try it

Python 3.10 or newer. It runs on the CPU. The package is not on PyPI yet, so
install it from a clone:

```bash
git clone https://github.com/OhaoTech/articulate.git
cd articulate
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[usd,sim,dev]"
```

Build the 20 pilot objects and check one:

```bash
niua-articulate build objects/
niua-articulate check objects/drawer-cabinet-02/model.usda objects/drawer-cabinet-02/model.urdf
```

```text
PASS  objects/drawer-cabinet-02/model.usda  (usd.sim-ready@1)
PASS  objects/drawer-cabinet-02/model.urdf  (articulated.sim-ready@1)
```

Now check the same cabinet with one mistake in it:

```bash
niua-articulate check objects/drawer-cabinet-02/broken/zero_mass.urdf
```

It prints `FAIL`, names the part (`drawer_1`) and says why: a moving part has a
mass of 0, and MuJoCo refuses to load it.

From Python:

```python
from articulate import build, to_urdf
print(to_urdf(build("drawer-cabinet-02")))
```

Run the tests:

```bash
python -m pytest -q
```

## Proof

There are two contracts, and both run on the CPU:

- `usd.sim-ready@1` reads the OpenUSD file and checks its units, masses,
  inertia, joints and collision shapes.
- `articulated.sim-ready@1` runs the URDF or MJCF file through
  [simcheck](https://pypi.org/project/simcheck/) (Apache-2.0). It loads the file
  in MuJoCo, moves the joints through their range, and checks resting contacts,
  mass and inertia.

You can check the whole pilot set yourself:

```bash
niua-articulate check objects/*/model.usda objects/*/model.urdf objects/*/model.xml
niua-articulate check objects/*/broken/*.urdf
```

On 28 December 2026, in a clean clone, all 60 good files passed and all 110
broken URDF files failed, as they should.

The public CI runs the tests and the room scene below on every push to `main`.
It does not run the whole pilot set through MuJoCo yet.

## Pilot set

5 families x 4 sizes: drawer cabinets, door cabinets, chests with hinged lids,
cabinets with sliding doors on staggered tracks, desks with a drawer.

## Generated variants

Each family has parameter ranges (`articulate/generate.py`): sizes in whole
centimetres across what real furniture comes in, and 2 to 6 drawers, 1 or 2
doors. Sampling is seeded, so a seed and a count name one exact set.

```bash
niua-articulate build catalog/ --per-family 200
```

This writes the 20 pilot objects plus 1,000 generated ones, with their broken
variants. The public CI does not check the generated set.

## Scenes

A scene is a whole small space written as code instead of one object. The first
is `room-door-drawer-01` (`articulate/scenes.py`): a room with a hinged door that
swings into it and a console with a sliding drawer. It is kept out of the pilot
set and the generated catalog.

```bash
niua-articulate build out/ --scenes
niua-articulate check out/room-door-drawer-01/model.usda
niua-articulate check out/room-door-drawer-01/model.urdf --sweep
```

The public CI runs these checks on every push to `main`.
[The run of 1 December 2026](https://github.com/OhaoTech/articulate/actions/runs/46737385206)
printed (paths shortened):

```text
PASS  room-door-drawer-01/model.usda  (usd.sim-ready@1)
PASS  room-door-drawer-01/model.urdf  (articulated.sim-ready@1)
      sweep door_hinge: max_penetration=0.0 m (collision_free)
      sweep drawer_slide: max_penetration=0.0 m (collision_free)
```

The build also writes four broken variants of the scene: `zero_mass`,
`inverted_limits`, `missing_collision` and `door_into_console`, a console pushed
into the door's swing. At rest nothing touches in that last one, so only moving
the door through its range finds the hit:

```bash
niua-articulate check out/room-door-drawer-01/broken/door_into_console.urdf --sweep
```

```text
      sweep door_hinge: max_penetration=0.2605 m (COLLIDES)
      sweep drawer_slide: max_penetration=0.0 m (collision_free)
```

The other three fail the checker too. The public CI tests only
`door_into_console` so far.

The sweep moves one joint at a time and looks at collision shapes only. It is
not a physics replay.

## Mesh compiler

`niua-articulate compile` takes a mesh (`.glb`, `.obj`, `.stl` or `.ply`) and
writes a folder that a simulator can load. Install the extra packages, make a
small test mesh and compile it:

```bash
pip install -e ".[usd,compile]"
python -c "import trimesh; trimesh.creation.annulus(r_min=0.04, r_max=0.06, height=0.08).export('ring.stl')"
niua-articulate compile ring.stl --out compiled_ring/ --verify
```

Outputs inside `compiled_ring/`:

- `asset.usda`: the OpenUSD file, with mass and one collision shape per hull
- `colliders/hull_00.stl` and so on: convex hulls from CoACD, which keep the
  hole in the ring open
- `sdf_32.bin` and `sdf_32.json`: a 32 x 32 x 32 `float32` signed distance grid
- `model.xml`: a MuJoCo MJCF file that uses the same hulls
- `receipt.json`: hull count, cavity ratio, mass, inertia and the
  `usd.sim-ready@1` verdict

## Bench

50 plain requests for furniture. A model answers each one with a URDF, and the
answer must be the right object and pass the physics check. The tasks, the
results so far and how it works are in [`bench/README.md`](bench/README.md).

## Licence

- Code: Apache License 2.0, see [`LICENSE`](LICENSE).
- Data: Creative Commons Attribution 4.0 International (CC BY 4.0), see
  [`LICENSE-DATA`](LICENSE-DATA).
