"""Configuration for custom mesh terrains."""

from dataclasses import MISSING

from isaaclab.terrains.terrain_generator_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

from . import loco_mesh_terrains


@configclass
class MeshHurdlesTerrainCfg(SubTerrainBaseCfg):
    """Configuration for repeated box hurdles along the forward x direction."""

    function = loco_mesh_terrains.hurdles_terrain

    mode: str = MISSING
    """One of: flat, single, progressive, exact, randomized."""

    num_hurdles: int = 3
    hurdle_length: float = 2.4
    hurdle_thickness: float = 0.05
    hurdle_height: float = 0.30
    hurdle_spacing: float = 1.10
    first_hurdle_offset: float = 0.65

    roughness: float = 0.0
    platform_width: float = 1.0

    position_jitter: float = 0.05
    lateral_jitter: float = 0.03
    height_jitter: float = 0.02

    horizontal_scale: float = 0.05
    vertical_scale: float = 0.005
    slope_threshold: float | None = 0.75
