"""Industrial mesh compiler: raw 3D mesh (GLB/OBJ/STL/PLY) -> CoACD concave colliders,
3D Signed Distance Field (.bin + .json), multi-hull OpenUSD (UsdPhysics), MuJoCo MJCF,
and receipt.

Simulation only, no hardware tested.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .emit_usd import _f, _fe, _v3, _v3e, usd_ident
from .model import DENSITY
from .usd_check import check_usd
from .wrap_mesh import _load_single_mesh


def bake_sdf_grid(
    mesh: Any,
    resolution: int = 32,
    pad_ratio: float = 0.14,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bake a centered (R, R, R) float32 signed distance grid around `mesh`.

    Negative values lie inside solid geometry; positive values lie in free space
    (including open interior cavities of cups, bowls, crates, and teapots).
    """
    from scipy.ndimage import binary_fill_holes, distance_transform_edt

    if resolution < 8:
        raise ValueError(f"resolution must be >= 8, got {resolution}")

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    bmin, bmax = bounds[0], bounds[1]
    span = np.maximum(bmax - bmin, 1e-4)
    total_span = float(np.max(span)) * (1.0 + 2.0 * float(pad_ratio))
    step = total_span / float(resolution)
    center = 0.5 * (bmin + bmax)
    origin = center - 0.5 * total_span

    solid = np.zeros((resolution, resolution, resolution), dtype=bool)
    try:
        n_samples = min(96000, max(24000, int(resolution ** 3)))
        surf_pts, _ = mesh.sample(n_samples, return_index=True)
        pts = np.vstack([np.asarray(mesh.vertices, dtype=np.float64), np.asarray(surf_pts, dtype=np.float64)])
        if len(pts) > 0:
            idx = np.floor((pts - origin) / step).astype(int)
            mask = np.all((idx >= 0) & (idx < resolution), axis=1)
            idx = idx[mask]
            solid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
            solid = binary_fill_holes(solid)
    except Exception:
        pass

    if not np.any(solid):
        ijk = np.indices((resolution, resolution, resolution), dtype=np.float64).transpose(1, 2, 3, 0)
        centers = origin + (ijk + 0.5) * step
        solid = np.all((centers >= bmin) & (centers <= bmax), axis=-1)

    dist_out = distance_transform_edt(~solid).astype(np.float32) * np.float32(step)
    dist_in = distance_transform_edt(solid).astype(np.float32) * np.float32(step)
    sdf = np.where(solid, -dist_in + np.float32(0.5 * step), dist_out - np.float32(0.5 * step)).astype(np.float32)

    meta: dict[str, Any] = {
        "resolution": [int(resolution), int(resolution), int(resolution)],
        "dtype": "float32_le",
        "order": "C_xyz",
        "origin_m": [round(float(x), 6) for x in origin],
        "voxel_size_m": round(float(step), 6),
        "domain_size_m": round(float(total_span), 6),
        "solid_voxel_fraction": round(float(np.mean(solid)), 4),
    }
    return sdf, meta


def decompose_convex_hulls(
    mesh: Any,
    threshold: float = 0.05,
    max_convex_hull: int = 16,
) -> tuple[list[Any], str]:
    """Decompose `mesh` into convex collider hulls.

    Uses `coacd` when available; falls back to connected-component convex hulls
    via `trimesh` otherwise.
    """
    import trimesh

    try:
        import coacd

        c_mesh = coacd.Mesh(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int32),
        )
        parts = coacd.run_coacd(
            c_mesh,
            threshold=float(threshold),
            max_convex_hull=int(max_convex_hull),
            preprocess_mode="auto",
            mcts_max_depth=3,
        )
        hulls = []
        for verts, faces in parts:
            hm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
            if len(hm.faces) >= 4 and hm.volume > 1e-10:
                hulls.append(hm)
        if hulls:
            return hulls[:max_convex_hull], "coacd"
    except ImportError:
        pass

    hulls = []
    try:
        comps = mesh.split(only_watertight=False)
    except Exception:
        comps = [mesh]
    for comp in comps[:max_convex_hull]:
        if len(comp.faces) < 4:
            continue
        ch = comp.convex_hull
        if len(ch.faces) >= 4 and ch.volume > 1e-10:
            hulls.append(ch)
    if not hulls:
        hulls = [mesh.convex_hull]
    return hulls, "trimesh_convex_hull_fallback"


def compile_mesh_asset(
    mesh_path: str,
    out_dir: str,
    name: Optional[str] = None,
    mass_kg: Optional[float] = None,
    density: float = DENSITY["wood"],
    scale: float = 1.0,
    sdf_res: int = 32,
    coacd_threshold: float = 0.05,
    max_hulls: int = 16,
    verify: bool = False,
) -> dict[str, Any]:
    """Compile a 3D mesh into a multi-hull OpenUSD + MuJoCo + 3D SDF asset bundle."""
    mesh = _load_single_mesh(mesh_path, scale=scale)
    root = usd_ident(name or Path(mesh_path).stem)

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    ext = [max(float(bounds[1][k] - bounds[0][k]), 1e-4) for k in range(3)]
    centroid = tuple(float((bounds[0][k] + bounds[1][k]) / 2.0) for k in range(3))

    single_hull = mesh.convex_hull
    single_vol = max(abs(float(single_hull.volume)), 1e-9)

    hulls, decomp_backend = decompose_convex_hulls(
        mesh,
        threshold=coacd_threshold,
        max_convex_hull=max_hulls,
    )
    coacd_vol = sum(abs(float(h.volume)) for h in hulls)
    cavity_ratio = float(np.clip(1.0 - (coacd_vol / single_vol), 0.0, 0.92))

    vol = coacd_vol if coacd_vol > 1e-9 else (
        abs(float(mesh.volume)) if mesh.is_volume and abs(float(mesh.volume)) > 1e-9 else (0.5 * ext[0] * ext[1] * ext[2])
    )
    mass = float(mass_kg) if mass_kg is not None else max(0.05, vol * float(density))
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"mass must be finite and > 0, got {mass}")

    sx, sy, sz = ext
    ixx = mass * (sy * sy + sz * sz) / 12.0
    iyy = mass * (sx * sx + sz * sz) / 12.0
    izz = mass * (sx * sx + sy * sy) / 12.0

    sdf_arr, sdf_meta = bake_sdf_grid(mesh, resolution=sdf_res, pad_ratio=0.14)

    out_path = Path(out_dir)
    col_dir = out_path / "colliders"
    col_dir.mkdir(parents=True, exist_ok=True)

    vis_obj = mesh.export(file_type="obj")
    if isinstance(vis_obj, str):
        vis_obj = vis_obj.encode("utf-8")
    (out_path / "visual.obj").write_bytes(vis_obj)
    (out_path / "visual.stl").write_bytes(mesh.export(file_type="stl"))

    for idx, hm in enumerate(hulls):
        (col_dir / f"hull_{idx:02d}.stl").write_bytes(hm.export(file_type="stl"))

    sdf_bin_name = f"sdf_{sdf_res}.bin"
    sdf_meta_name = f"sdf_{sdf_res}.json"
    (out_path / sdf_bin_name).write_bytes(sdf_arr.tobytes(order="C"))
    (out_path / sdf_meta_name).write_text(json.dumps(sdf_meta, indent=2) + "\n", encoding="utf-8")

    # Emit OpenUSD (.usda) with multi-hull colliders
    lo_s = f"({_f(float(bounds[0][0]))}, {_f(float(bounds[0][1]))}, {_f(float(bounds[0][2]))})"
    hi_s = f"({_f(float(bounds[1][0]))}, {_f(float(bounds[1][1]))}, {_f(float(bounds[1][2]))})"

    usda_lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        '    doc = "Compiled by NIUA Articulate v0.2.0 (simulation only, no hardware tested)."',
        ")",
        "",
        f'def Xform "{root}" (',
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        ")",
        "{",
        f"    float physics:mass = {_f(mass)}",
        f"    point3f physics:centerOfMass = {_v3(centroid)}",
        f"    float3 physics:diagonalInertia = {_v3e((ixx, iyy, izz))}",
        "    quatf physics:principalAxes = (1, 0, 0, 0)",
        "",
        '    def Xform "Colliders"',
        "    {",
    ]
    for idx, hm in enumerate(hulls):
        h_verts = ", ".join(f"({_f(float(v[0]))}, {_f(float(v[1]))}, {_f(float(v[2]))})" for v in hm.vertices)
        h_counts = ", ".join(["3"] * len(hm.faces))
        h_indices = ", ".join(str(int(i)) for f in hm.faces for i in f)
        hb = hm.bounds
        hlo = f"({_f(float(hb[0][0]))}, {_f(float(hb[0][1]))}, {_f(float(hb[0][2]))})"
        hhi = f"({_f(float(hb[1][0]))}, {_f(float(hb[1][1]))}, {_f(float(hb[1][2]))})"
        usda_lines.extend([
            f'        def Mesh "Hull_{idx:02d}" (',
            '            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
            "        )",
            "        {",
            f"            float3[] extent = [{hlo}, {hhi}]",
            '            uniform token physics:approximation = "convexHull"',
            '            uniform token purpose = "guide"',
            f"            int[] faceVertexCounts = [{h_counts}]",
            f"            int[] faceVertexIndices = [{h_indices}]",
            f"            point3f[] points = [{h_verts}]",
            "        }",
        ])

    vis_verts = ", ".join(f"({_f(float(v[0]))}, {_f(float(v[1]))}, {_f(float(v[2]))})" for v in mesh.vertices)
    vis_counts = ", ".join(["3"] * len(mesh.faces))
    vis_indices = ", ".join(str(int(i)) for f in mesh.faces for i in f)
    usda_lines.extend([
        "    }",
        "",
        '    def Mesh "Visual"',
        "    {",
        f"        float3[] extent = [{lo_s}, {hi_s}]",
        f"        int[] faceVertexCounts = [{vis_counts}]",
        f"        int[] faceVertexIndices = [{vis_indices}]",
        f"        point3f[] points = [{vis_verts}]",
        "    }",
        "}",
    ])
    usda_path = out_path / "asset.usda"
    usda_path.write_text("\n".join(usda_lines) + "\n", encoding="utf-8", newline="\n")

    # Emit MuJoCo MJCF model.xml
    mesh_assets = "\n".join(
        f'    <mesh name="col_{idx:02d}" file="colliders/hull_{idx:02d}.stl"/>'
        for idx in range(len(hulls))
    )
    col_geoms = "\n".join(
        f'      <geom name="col_{idx:02d}" type="mesh" mesh="col_{idx:02d}" rgba="0.8 0.9 0.3 0" friction="0.8 0.01 0.001"/>'
        for idx in range(len(hulls))
    )
    mjcf = f"""<mujoco model="{root}">
  <compiler angle="radian" meshdir="."/>
  <asset>
    <mesh name="vis_mesh" file="visual.stl"/>
{mesh_assets}
  </asset>
  <worldbody>
    <body name="{root}" pos="0 0 {max(ext[2], 0.05):.5f}">
      <freejoint name="root"/>
      <inertial pos="{_f(centroid[0])} {_f(centroid[1])} {_f(centroid[2])}" mass="{_f(mass)}" diaginertia="{_fe(ixx)} {_fe(iyy)} {_fe(izz)}"/>
      <geom name="visual" type="mesh" mesh="vis_mesh" rgba="0.86 0.89 0.94 1" contype="0" conaffinity="0"/>
{col_geoms}
    </body>
  </worldbody>
</mujoco>
"""
    mj_path = out_path / "model.xml"
    mj_path.write_text(mjcf, encoding="utf-8", newline="\n")

    usd_verdict: Optional[str] = None
    usd_failures: list[dict[str, str]] = []
    if verify:
        res = check_usd(str(usda_path))
        usd_verdict = res["verdict"]
        usd_failures = res["failures"]

    receipt = {
        "prim": root,
        "mass_kg": round(mass, 5),
        "extents_m": [round(float(x), 4) for x in ext],
        "diag_inertia": [round(ixx, 7), round(iyy, 7), round(izz, 7)],
        "decomposition_backend": decomp_backend,
        "hull_count": len(hulls),
        "cavity_ratio": round(cavity_ratio, 4),
        "sdf_resolution": int(sdf_res),
        "sdf_bin": sdf_bin_name,
        "sdf_meta": sdf_meta_name,
        "usd_file": "asset.usda",
        "mjcf_file": "model.xml",
        "usd_verdict": usd_verdict,
        "usd_failures": usd_failures,
        "scope": "simulation only, no hardware tested",
    }
    (out_path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
