"""Custom mesh terrains for AME locomotion tasks."""

from __future__ import annotations

import numpy as np
import trimesh
from typing import TYPE_CHECKING

from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.terrains.trimesh.utils import make_plane

if TYPE_CHECKING:
    from . import loco_mesh_terrains_cfg


_PROGRESSIVE_HURDLE_STAGES = (
    (1, 0.10, 1.30, False),
    (1, 0.15, 1.30, False),
    (2, 0.15, 1.30, False),
    (3, 0.20, 1.20, False),
    (3, 0.30, 1.20, False),
    (3, 0.30, 1.10, False),
    (3, 0.30, 1.10, True),
)


def _make_ground(cfg: loco_mesh_terrains_cfg.MeshHurdlesTerrainCfg) -> trimesh.Trimesh:
    if cfg.roughness <= 0.0:
        return make_plane(cfg.size, 0.0, center_zero=False)

    width_pixels = int(cfg.size[0] / cfg.horizontal_scale) + 1
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale) + 1
    noise = np.random.uniform(-cfg.roughness, cfg.roughness, (width_pixels, length_pixels))
    platform_px = int(cfg.platform_width / cfg.horizontal_scale)
    center_x = width_pixels // 2
    center_y = length_pixels // 2
    half = platform_px // 2
    noise[center_x - half : center_x + half, center_y - half : center_y + half] = 0.0
    height_field = np.rint(noise / cfg.vertical_scale).astype(np.int16)
    vertices, triangles = convert_height_field_to_mesh(
        height_field, cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold
    )
    return trimesh.Trimesh(vertices=vertices, faces=triangles)


def _stage_from_difficulty(difficulty: float) -> tuple[int, float, float, bool]:
    stage_idx = min(int(difficulty * len(_PROGRESSIVE_HURDLE_STAGES)), len(_PROGRESSIVE_HURDLE_STAGES) - 1)
    return _PROGRESSIVE_HURDLE_STAGES[stage_idx]


def _resolve_hurdles(
    difficulty: float, cfg: loco_mesh_terrains_cfg.MeshHurdlesTerrainCfg
) -> tuple[int, float, float, bool]:
    if cfg.mode == "flat":
        return 0, 0.0, cfg.hurdle_spacing, False
    if cfg.mode == "single":
        _, height, _, randomize = _stage_from_difficulty(difficulty)
        return 1, height, cfg.hurdle_spacing, randomize
    if cfg.mode == "progressive":
        return _stage_from_difficulty(difficulty)
    if cfg.mode == "exact":
        return cfg.num_hurdles, cfg.hurdle_height, cfg.hurdle_spacing, False
    if cfg.mode == "randomized":
        return cfg.num_hurdles, cfg.hurdle_height, cfg.hurdle_spacing, True
    raise ValueError(f"Unknown hurdle terrain mode: {cfg.mode}")


def hurdles_terrain(
    difficulty: float, cfg: loco_mesh_terrains_cfg.MeshHurdlesTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a flat or lightly rough terrain with repeated box hurdles."""

    num_hurdles, height, spacing, randomize = _resolve_hurdles(difficulty, cfg)
    meshes = [_make_ground(cfg)]

    if num_hurdles > 0:
        center_x = cfg.size[0] * 0.5
        center_y = cfg.size[1] * 0.5
        start_x = center_x + cfg.first_hurdle_offset
        for hurdle_idx in range(num_hurdles):
            x = start_x + hurdle_idx * spacing
            y = center_y
            current_height = height
            current_spacing_jitter = 0.0
            if randomize:
                x += np.random.uniform(-cfg.position_jitter, cfg.position_jitter)
                y += np.random.uniform(-cfg.lateral_jitter, cfg.lateral_jitter)
                current_height += np.random.uniform(-cfg.height_jitter, cfg.height_jitter)
                current_spacing_jitter = np.random.uniform(-cfg.position_jitter, cfg.position_jitter)
            x += current_spacing_jitter
            current_height = max(0.02, current_height)
            hurdle_mesh = trimesh.creation.box(
                extents=(cfg.hurdle_thickness, cfg.hurdle_length, current_height),
                transform=trimesh.transformations.translation_matrix((x, y, current_height * 0.5)),
            )
            meshes.append(hurdle_mesh)

    origin = np.array((cfg.size[0] * 0.5, cfg.size[1] * 0.5, 0.0))
    return meshes, origin
