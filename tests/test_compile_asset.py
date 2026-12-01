"""Tests for niua-articulate compile (CoACD/convex colliders + 3D SDF baking + OpenUSD + MJCF)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from articulate.cli import main as cli_main  # noqa: E402
from articulate.compile_asset import bake_sdf_grid, compile_mesh_asset  # noqa: E402


def _make_hollow_cup(trimesh):
    """Build a thick-walled open-top hollow cup mesh centred at XY=0, z in [0, 0.14]."""
    bottom = trimesh.creation.cylinder(radius=0.055, height=0.020, sections=24)
    bottom.apply_translation([0.0, 0.0, 0.010])
    parts = [bottom]
    n_seg = 16
    for k in range(n_seg):
        ang = 2.0 * np.pi * k / n_seg
        seg = trimesh.creation.box(extents=(0.014, 0.022, 0.120))
        seg.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 0, 1]))
        seg.apply_translation([0.047 * np.cos(ang), 0.047 * np.sin(ang), 0.080])
        parts.append(seg)
    return trimesh.util.concatenate(parts)


def test_bake_sdf_grid_distinguishes_solid_wall_from_hollow_cup_cavity():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("scipy")

    box = trimesh.creation.box(extents=(0.24, 0.24, 0.24))
    sdf_box, meta_box = bake_sdf_grid(box, resolution=24)
    assert sdf_box.shape == (24, 24, 24)
    assert sdf_box.dtype == np.float32
    assert sdf_box[12, 12, 12] < 0.0
    assert sdf_box[0, 0, 0] > 0.0
    assert meta_box["resolution"] == [24, 24, 24]

    cup = _make_hollow_cup(trimesh)
    sdf_cup, meta_cup = bake_sdf_grid(cup, resolution=32)
    origin = np.array(meta_cup["origin_m"], dtype=np.float64)
    step = float(meta_cup["voxel_size_m"])

    # Center of open cup interior (0, 0, 0.085) must stay free space (> 0)
    inner_idx = np.clip(np.round((np.array([0.0, 0.0, 0.085]) - origin) / step - 0.5).astype(int), 0, 31)
    assert float(sdf_cup[tuple(inner_idx)]) > 0.0


def test_compile_mesh_asset_cli_writes_hulls_sdf_usd_and_mjcf(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("scipy")

    cup = _make_hollow_cup(trimesh)
    mesh_file = tmp_path / "hollow_cup.obj"
    cup.export(str(mesh_file))

    out_dir = tmp_path / "compiled"
    rc = cli_main(["compile", str(mesh_file), "--out", str(out_dir), "--sdf-res", "24", "--json"])
    assert rc == 0

    assert (out_dir / "asset.usda").is_file()
    assert (out_dir / "model.xml").is_file()
    assert (out_dir / "sdf_24.bin").is_file()
    assert (out_dir / "sdf_24.json").is_file()
    assert (out_dir / "receipt.json").is_file()
    hull_files = list((out_dir / "colliders").glob("hull_*.stl"))
    assert len(hull_files) >= 1

    sdf_raw = np.fromfile(out_dir / "sdf_24.bin", dtype=np.float32)
    assert sdf_raw.size == 24 * 24 * 24
    receipt = json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["sdf_resolution"] == 24
    assert receipt["scope"] == "simulation only, no hardware tested"
    assert receipt["mass_kg"] > 0

    usda = (out_dir / "asset.usda").read_text(encoding="utf-8")
    assert "PhysicsRigidBodyAPI" in usda
    assert "PhysicsCollisionAPI" in usda
